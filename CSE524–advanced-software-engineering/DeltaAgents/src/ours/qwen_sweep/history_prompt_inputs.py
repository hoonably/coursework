"""Rebuild history-prompt inputs from the frozen 50-commit proposal study.

Run datasets/setup_50.py first. On the original study checkout, export_feedback
can make a compact portable bundle of the original input signatures and feedback.
Set HISTORY_PROMPT_RECEIPTS to the exported JSON on a second checkout.
"""
import argparse
from functools import lru_cache
import hashlib
import os
from pathlib import Path

from cohort_data import CACHE, PORTABLE, read, save
from run_proposal_50 import (FEEDBACK, KEEP, ROOT, SELECT, candidate_cards, decision_schema,
                             encode, history_card, history_vectors, key, observations)

DATASET = CACHE.parents[2] / "datasets/cohort-50/manifest.json"
POLICY = "proposal-50-v1/qwen8/full_pipeline"
BUNDLE_SHA256 = "e8b7428ec5e12a99326590c7886cf9cb931ee6203eeccc4565472c397892e712"


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def load_cases():
    """List portable cases with absolute paths, in the pinned manifest order."""
    manifest = read(DATASET)
    installed = PORTABLE / "cohort.json"
    if not installed.is_file() or read(installed) != manifest:
        raise ValueError("Install the pinned cohort with python datasets/setup_50.py")
    return [dict(row, path=str(PORTABLE / row['path']), portable=True) for row in manifest['cases']]


@lru_cache(maxsize=1)
def _cases():
    cases = load_cases()
    return {case['post']: case for case in cases}


def _canonical(case):
    row = _cases()[case['post']]
    if any(case[field] != row[field] for field in ('project', 'case')) or int(case['date']) != row['date']:
        raise ValueError(f"Case differs from frozen cohort: {row['post']}")
    return row


def _earlier(case):
    prior = [row for row in _cases().values()
             if row['project'] == case['project'] and row['date'] < case['date']]
    return sorted(prior, key=lambda row: (row['date'], row['post']))[-KEEP:]


@lru_cache(maxsize=1)
def _bundle(path):
    result = read(Path(path))
    if digest(result) != BUNDLE_SHA256 or result['policy'] != POLICY:
        raise ValueError("Portable proposal signatures or feedback changed")
    return result['cases']


@lru_cache(maxsize=1)
def _protocol():
    return {r['post']: r for r in read(ROOT / 'protocol.json')['cases']}


def _original_dir(case):
    return ROOT / 'qwen8' / case['project']


@lru_cache(maxsize=50)
def _original_rank(uid):
    case = _cases()[uid]
    row = _protocol()[uid]
    receipts = _original_dir(case) / 'receipts' / uid / 'rank/raw'
    files = sorted(receipts.glob('*.json'))
    if not files or [p.stem for p in files] != [f'{i:04}' for i in range(len(files))]:
        raise ValueError(f"Missing original raw ranking receipts for {uid}")
    project = case['project']
    if project == 'commons-cli-expansion':
        original_path = CACHE / project / 'cases' / uid / 'initial/pre.json'
    else:
        original_path = CACHE / 'history-selection' / project / uid[:12] / 'pre.json'
    original = read(original_path)
    if digest(original) != row['parent_sha']:
        raise ValueError(f'Original parent observation differs for {uid}')
    # The portable archive removes timings, environment metadata, and error logs.
    compact = {ident: dict(outcomes=v['outcomes'], reached=v.get('reached', []),
                           **({'error': True} if v.get('error') else {}))
               for ident, v in original['mutants'].items()}
    return dict(plan_sha=row['plan_sha'], original_parent_sha=row['parent_sha'],
                portable_parent_sha=digest(dict(original=original['original'], mutants=compact)),
                raw_signatures=[read(p)['signature'] for p in files])


def _plan_and_parent(case, rank):
    folder = Path(case['path'])
    plan, parent = read(folder / 'plan.json'), read(folder / 'initial/pre.json')
    if (plan['post'] != case['post'] or plan['project'] != case['project'] or
            (digest(plan), digest(parent)) != (rank['plan_sha'], rank['portable_parent_sha'])):
        raise ValueError(f"Plan or parent observation differs from original proposal for {case['post']}")
    return plan, parent


def _raw_signatures(cards, parent):
    # Reconstruct the *original* raw-history jobs for an independent identity
    # check. Only the digests of these old jobs are retained, not their grades.
    signatures = []
    batch = {}
    chars = 0

    def signature():
        return digest(['qwen8', SELECT, {'candidates': batch}, decision_schema(batch)])

    for ident in sorted(cards, key=lambda i: key('proposal50/order/' + i)):
        card = dict(cards[ident], parent_history=parent[ident])
        length = len(encode(card))
        if batch and (len(batch) >= 12 or chars + length > 35000):
            signatures.append(signature())
            batch = {}
            chars = 0
        batch[key('proposal50/candidate/' + ident)[:12]] = card
        chars += length
    if batch:
        signatures.append(signature())
    return signatures


@lru_cache(maxsize=50)
def _original_feedback(uid):
    case = _cases()[uid]
    base = _original_dir(case)
    plan, parent = _plan_and_parent(case, _original_rank(uid))
    run = read(base / 'native' / f'{uid}.json')['runs']['full_pipeline']
    selected = read(base / 'native' / f'{uid}.decision.json')['selected']
    if len(selected) != len(set(selected)) or set(selected) != set(run['mutants']):
        raise ValueError(f"Native evidence does not match selected mutants for {uid}")
    # JSON files sort dict keys. Restore the original selected-mutant order
    # before reconstructing the list serialized into the feedback request.
    run['mutants'] = {ident: run['mutants'][ident] for ident in selected}
    evidence = observations(plan, parent, run)
    schema = dict(type='object', properties={'summary': {'type': 'string'}},
                  required=['summary'], additionalProperties=False)
    signature = digest(['qwen8', FEEDBACK, {'execution': evidence}, schema])
    receipt = read(base / 'receipts' / uid / 'feedback/0000.json')
    memory = dict(summary=receipt['answer']['summary'][:1000], observed_mutants=len(evidence),
                  observed_pairs=sum(v['observed'] for v in evidence),
                  witness_pairs=sum(v['confirmed_witnesses'] for v in evidence))
    original = read(base / 'completed' / f'{uid}.json')['memory']
    if signature != receipt['signature'] or dict(memory, post=uid, date=case['date']) != original:
        raise ValueError(f"Original feedback signature or recorded memory differs for {uid}")
    return {'signature': signature, 'memory': memory}


def export_feedback(path):
    """Pack reference signatures and verified historical feedback for offline reuse."""
    cases = {uid: dict(rank=_original_rank(uid), feedback=_original_feedback(uid))
             for uid, case in _cases().items()}
    bundle = dict(policy=POLICY, cases=cases)
    if digest(bundle) != BUNDLE_SHA256:
        raise ValueError(f"Original proposal inputs changed: {digest(bundle)}")
    save(Path(path), bundle)


def _rank(case):
    path = os.environ.get('HISTORY_PROMPT_RECEIPTS')
    return _bundle(path)[case['post']]['rank'] if path else _original_rank(case['post'])


def _feedback(case):
    path = os.environ.get('HISTORY_PROMPT_RECEIPTS')
    return _bundle(path)[case['post']]['feedback'] if path else _original_feedback(case['post'])


def case_inputs(case):
    """Return (distance order, source cards, parent cards, prior policy summaries).

    Candidate keys are offline join keys. Give the model only freshly aliased
    cards, and exclude static order and provenance from prompts. All histories
    use the same frozen Qwen policy and the three latest strictly earlier
    same-project commits, ordered from oldest to newest.
    """
    case = _canonical(case)
    rank = _rank(case)
    plan, raw = _plan_and_parent(case, rank)
    ordered = sorted(plan['candidates'], key=lambda row: (row['distance'], row['id']))
    order = [row['id'] for row in ordered]
    cards = candidate_cards(case, plan)
    parent = {ident: history_card(v) for ident, v in history_vectors(raw).items()}
    if len(order) != case['size'] or set(cards) != set(order) or set(parent) != set(order):
        raise ValueError(f"Candidate identity mismatch for {case['post']}")
    if _raw_signatures(cards, parent) != rank['raw_signatures']:
        raise ValueError(f"Source or parent cards differ from original proposal packets for {case['post']}")
    prior = [dict(_feedback(row)['memory']) for row in _earlier(case)]
    return order, cards, parent, prior


def input_provenance(case):
    """Return private audit metadata that must stay outside model packets."""
    case = _canonical(case)
    prior = [{'post': r['post'], 'date': r['date'], 'signature': _feedback(r)['signature'],
              'summary_sha256': digest(_feedback(r)['memory'])} for r in _earlier(case)]
    return dict(post=case['post'], project=case['project'], date=case['date'],
                **_rank(case), policy=POLICY, earlier=prior, bundle_sha256=BUNDLE_SHA256)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-feedback', type=Path, required=True)
    export_feedback(parser.parse_args().export_feedback)
