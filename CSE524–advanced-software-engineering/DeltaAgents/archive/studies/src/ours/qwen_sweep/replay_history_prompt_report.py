"""Independent CPU audit of frozen source inputs, oracle labels and ranking measures.

--inputs-only audits the benchmark split, population and parent evidence without
opening any current labels. The full check follows development-choice.json and
requires the archived grades and results emitted by history_prompt_report.py.
It only reads tracked files and requires Python's standard library.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import tarfile

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'datasets/cohort-50'
REPORT = ROOT / 'docs/final-evaluation/history-prompts'


def load(path):
    with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf8') as stream:
        return json.load(stream)


def check(actual, expected, location):
    if isinstance(expected, float) and actual is not None:
        if math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            return
    if actual != expected:
        raise ValueError(f'{location}: expected {expected!r}, got {actual!r}')


def benchmark(inputs_only):
    manifest = load(DATA / 'manifest.json')
    specs = manifest['cases']
    cases = load(REPORT / 'case-inputs.json.gz')
    archive = DATA / manifest['archive']['path']
    with archive.open('rb') as stream:
        check(hashlib.file_digest(stream, 'sha256').hexdigest(), manifest['archive']['sha256'], 'cohort archive')
    selected = {}
    for project in manifest['projects']:
        members = sorted((c for c in specs if c['project'] == project), key=lambda c: (c['date'], c['post']))
        for index, meta in enumerate(members[-8:]):
            uid = meta['post']
            c = cases[uid]
            for field in ('case', 'date', 'project'):
                check(c[field], meta[field], f'{uid}/{field}')
            check(c['split'], 'development' if index < 4 else 'final', uid)
            prior = [(r['date'], r['post']) for r in members if r['date'] < c['date']][-3:]
            for records in (c['provenance']['earlier'], c['retrieval_provenance']['prior_commits']):
                check([(r['date'], r['post']) for r in records], prior, f'{uid}/earlier')
            check(len(c['order']), meta['size'], uid)
            selected[meta['path']] = uid
    check(set(selected.values()), set(cases), 'selected commits')
    requested = ('plan.json', 'initial/pre.json') if inputs_only else ('plan.json', 'initial/pre.json', 'labels.json')
    files = {f'{path}/{kind}': (uid, kind) for path, uid in selected.items() for kind in requested}
    truth = {}
    with tarfile.open(archive, mode='r|gz') as tar:
        for member in tar:
            if member.name not in files:
                continue
            uid, kind = files.pop(member.name)
            c = cases[uid]
            with tar.extractfile(member) as stream:
                obj = json.load(stream)
            if kind == 'plan.json':
                rows = sorted(obj['candidates'], key=lambda r: (r['distance'], r['id']))
                check(c['order'], [r['id'] for r in rows], f'{uid}/source order')
                for site in rows:
                    card = c['cards'][site['id']]
                    for field in ('file', 'function', 'original', 'replacement'):
                        check(card[field], site[field], f"{uid}/{site['id']}/{field}")
            elif kind == 'initial/pre.json':
                check(set(obj['mutants']), set(c['order']), uid)
                eligible = {t for t, obs in obj['original'].items() if obs is not None}
                for ident, row in obj['mutants'].items():
                    obs = row['outcomes']
                    known = {t for t in eligible if obs.get(t) is not None}
                    kills = sorted(t for t in known if obs[t] != obj['original'][t])
                    reached = sorted(eligible.intersection(row.get('reached', [])))
                    check(c['parent'][ident], dict(killed=len(kills), reached=len(reached),
                          unknown=len(eligible-known), example_kills=kills[:4], example_reaches=reached[:4]),
                          f'{uid}/{ident}/parent')
            else:
                check(set(obj), set(c['order']), f'{uid}/labels')
                truth[uid] = {i for i, label in obj.items() if label['relevant'] is True}
    check(files, {}, 'missing archive members')
    return cases, truth


def measured(order, positives):
    """Prefix-by-prefix recall, including K greater than a small commit's size."""
    ranks = [r for r, ident in enumerate(order, 1) if ident in positives]
    counts = [len(set(order[:k]) & positives) for k in range(1, 21)]
    return ranks, counts, mean(n/len(positives) for n in counts) if positives else None


def audit_stage(stage, results, receipts, cases, truth, selected):
    split = 'development' if stage == 'development' else 'final'
    group = {uid: c for uid, c in cases.items() if c['split'] == split}
    check(set(results['cohort']), set(group), stage)
    for uid, case in group.items():
        matched = [case['retrieved'][ident] for ident in truth[uid]]
        witnesses = sum(row['sites_with_witness'] > 0 for row in matched)
        check(results['cohort'][uid]['positive_sites_with_prior_witness'], witnesses, f'{uid}/history witnesses')
        check(results['cohort'][uid]['positive_history_matches'], dict(Counter(row['match'] for row in matched)),
              f'{uid}/positive match levels')
    manifest = load(DATA / 'manifest.json')['cases']
    published = load(ROOT / 'docs/final-evaluation/ensemble-verification/results.json')['ranks']['ensemble']
    ensemble = {m['post']: pos for m, pos in zip(manifest, published, strict=True)}
    grades = {}
    costs = {}
    for row in receipts:
        uid, scope, _, condition = row['key'].split('/')
        arm = f'{scope}/{condition}'
        costs[arm] = costs.get(arm, 0) + row['input_tokens']
        scores = grades.setdefault((uid, arm), {})
        for ident, digit in zip(row['candidate_ids'], row['answer']['grades'], strict=True):
            if ident in scores or digit not in '01234':
                raise ValueError(f'Duplicate or invalid grade in {uid}/{arm}/{ident}')
            scores[ident] = int(digit)
    if stage == 'development':
        arms = {'full/'+a for a in ('code', 'rip_code', 'parent', 'rip_parent', 'prose', 'retrieved')}
    else:
        arms = {'full/'+a for a in ('code', 'rip_code', 'rip_parent', selected)}
        arms.update('gate/'+a for a in ('code', 'rip_parent', selected))
    check(set(grades), {(u, a) for u in group for a in arms}, f'{stage}/registered experiment')
    check(set(results['arms']), arms | {'random', 'distance', 'parent_kills', 'ensemble'}, stage)
    auc = {}
    for arm, report in results['arms'].items():
        across_commits = []
        total_hits = dict.fromkeys(('5', '10', '20'), 0)
        total_positives = 0
        check(set(report['per_commit']), set(group), f'{stage}/{arm}')
        for uid, c in group.items():
            key = f'{stage}/{uid}/{arm}'
            result = report['per_commit'][uid]
            ids, pos = c['order'], truth[uid]
            parent = sorted(ids, key=lambda i: -c['parent'][i]['killed'])
            n = len(ids)
            gate = parent[:max(10, (3*n+9)//10)]
            check(results['cohort'][uid]['pool_positives'], len(set(gate)&pos), key)
            check(results['cohort'][uid]['pool'], len(gate), key)
            ideal = sorted(gate, key=lambda i: i not in pos) + parent[len(gate):]
            check(results['cohort'][uid]['pool_oracle_ranks'], measured(ideal, pos)[0], key)
            check(result['positives'], len(pos), key)
            total_positives += len(pos)
            if arm == 'random':
                curve = [min(k, n)/n for k in range(1, 21)]
                counts = [r*len(pos) for r in curve]
                score = mean(curve) if pos else None
            elif arm == 'ensemble':
                # The published ensemble exposes positive ranks instead of candidate IDs.
                ranks = ensemble[uid]
                check(result['positive_ranks'], ranks, key)
                check(len(ranks), len(pos), key)
                check(sorted(set(ranks)), ranks, key)
                if any(not 1 <= rank <= n for rank in ranks):
                    raise ValueError(f'Out-of-range ensemble rank in {key}')
                _, counts, score = measured(range(1, n+1), set(ranks))
            else:
                if arm in ('distance', 'parent_kills'):
                    order = ids if arm == 'distance' else parent
                else:
                    available = grades[uid, arm]
                    pool = gate if arm.startswith('gate/') else ids
                    check(set(available), set(pool), f'{key}/scored pool')
                    positions = {ident: ix for ix, ident in enumerate(ids)}
                    order = sorted(pool, key=lambda i: (-available[i], positions[i]))
                    order.extend(i for i in parent if i not in available)
                ranks, counts, score = measured(order, pos)
                check(result['positive_ranks'], ranks, key)
            check(result['aur'], score, key)
            if score is not None:
                across_commits.append(score)
            for k in total_hits:
                check(result['hits'][k], counts[int(k)-1], key)
                total_hits[k] += counts[int(k)-1]
        auc[arm] = mean(across_commits) if across_commits else None
        check(report['aggregate']['macro_aur20'], auc[arm], f'{stage}/{arm}/macro')
        check(report['cost']['input_tokens'], costs.get(arm, 0), f'{stage}/{arm}/tokens')
        for k, hits in total_hits.items():
            check(report['aggregate']['hits'][k], hits, f'{stage}/{arm}/hits@{k}')
            check(report['aggregate']['recall'][k], hits/total_positives if total_positives else None,
                  f'{stage}/{arm}/recall@{k}')
    if stage == 'development':
        winner = min(('prose', 'retrieved'), key=lambda a: (-auc['full/'+a], costs['full/'+a], a))
        check(selected, winner, 'locked development decision')
    else:
        secondary = results['secondary_parent_tiebreak']
        check(secondary['cost'], results['arms']['full/code']['cost'], 'grade reuse cost')
        for uid, c in group.items():
            by_parent = sorted(c['order'], key=lambda i: -c['parent'][i]['killed'])
            reranked = sorted(by_parent, key=lambda i: -grades[uid, 'full/code'][i])
            expected, _, score = measured(reranked, truth[uid])
            record = secondary['per_commit'][uid]
            check(record['positive_ranks'], expected, f'{uid}/grade tie break')
            check(record['aur'], score, f'{uid}/grade tie break')
        for name, row in results['selection'].items():
            saved = 1 - costs[name]/costs['full/code']
            check(row['saved'], saved, name)
            passes = saved >= 0.25 and auc[name] > max(auc['full/code'], auc['parent_kills'])
            check(row['passes'], passes, f'{stage}/{name}/deployment test')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--inputs-only', action='store_true')
    args = cli.parse_args()
    if not args.inputs_only:
        selected = load(REPORT / 'development-choice.json')['selected']
        archive = load(REPORT / 'graded-receipts.json.gz')
        results = load(REPORT / 'results.json')
    cases, truth = benchmark(args.inputs_only)
    print(f'Verified {len(cases)} frozen commits and {sum(len(c["order"]) for c in cases.values())} candidate inputs.')
    if not args.inputs_only:
        for stage in ('development', 'final-qwen', 'final-sol'):
            audit_stage(stage, results['stages'][stage], archive['stages'][stage]['receipts'], cases, truth, selected)
        print('Verified development choice, per-commit and pooled metrics, and final deployment gates.')


if __name__ == '__main__':
    main()
