"""Score the AST-excluded XGBoost ablation with frozen fault observations."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from statistics import mean
from unittest.mock import patch

import numpy as np
import datasets.score_fault_apfd as apfd
sys.path[:0] = ['src/ours/qwen_sweep', 'src']
import sol_ablation_50 as ablation

OUTPUT = Path('src/ours/results/sol-ablation-50-no-ast-fault.json')
BUDGET = 100
REPEATS = 100
WEIGHT = 0.25


def config_for(row):
    return tuple(row['semantic']), tuple(row['static']), row['min_child_weight']


def rank(scores):
    return {uid: np.argsort(-values, kind='stable').tolist() for uid, values in scores.items()}


def score_split(manifest, archive, evidence, cases, rankings):
    commit_ids = {case['post'] for case in cases}
    selected = [row for row in manifest if row['post'] in commit_ids]
    assert {row['post'] for row in selected} == commit_ids
    packed = dict(evidence, orders=rankings)
    with patch.object(apfd, 'load_inputs', return_value=(selected, archive, packed)):
        result = apfd.score(apfd.DATA, ['random', *rankings], None, BUDGET, REPEATS)
    # The confirmed replay counts null trigger outcomes as misses.
    methods = {name: {metric: bounds[0] for metric, bounds in metrics.items()}
               for name, metrics in result['all']['methods'].items()}
    return dict(registered=result['registered_commits'], qualified=result['all']['reproduced_commits'],
                methods=methods)


def prediction(model, config, cases):
    columns = ablation.feature_indices(*config[:2])
    return {case['post']: model.predict_proba(case['matrix'][:, columns])[:, 1] for case in cases}


def objective(f1, fault):
    # Give classification and fault revelation equal total weight.
    return mean((f1, mean((fault['median_apfd'], fault['detection_rate_at_budget']))))


def main():
    previous = json.loads(Path('src/ours/results/sol-ablation-50-tuned.json').read_bytes())
    rows = [row for row in previous['ablation']
            if row['min_child_weight']==WEIGHT and row['semantic'] and row['static'] and 'ast' not in row['static']]
    assert len(rows) == (2**7-1)*(2**3-1)
    eligible = {f'mixed_{index:03d}': row for index, row in enumerate(rows)}
    baseline = ((), tuple(group for group in ablation.ALL_STATIC if group != 'ast'), WEIGHT)
    models = {name: config_for(row) for name, row in eligible.items()} | {'mudelta_static_no_ast': baseline}
    manifest, archive, evidence = apfd.load_inputs(apfd.DATA)
    cases, digest = ablation.load_cases(Path('.local/datasets/ablation-sources').resolve())
    assert digest == previous['observation_sha256']
    train_cases, dev_cases, test_cases = ablation.split_cases(cases)
    for split, rows in zip(('train', 'development', 'holdout'), (train_cases, dev_cases, test_cases), strict=True):
        assert [row['post'] for row in rows] == [row['post'] for row in previous['splits'][split]['commits']]
    train, dev, holdout = map(ablation.assemble, (train_cases, dev_cases, test_cases))
    fit = partial(ablation.fit, train, dev, seed=previous['seed'])

    def fit_on_development(entry):
        name, config = entry
        outcome, model = fit(*config)
        if name in eligible:
            assert outcome == eligible[name], name
        return name, outcome, rank(prediction(model, config, dev_cases))

    print(f'Fitting {len(eligible)} mixed combinations and the static baseline.', flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        development = list(executor.map(fit_on_development, models.items()))
    print('Scoring development fault revelation.', flush=True)
    dev_scores = score_split(manifest, archive, evidence, dev_cases,
                             {name: ordering for name, _, ordering in development})
    scored = {}
    for name, outcome, _ in development:
        fault = dev_scores['methods'][name]
        scored[name] = dict(outcome, development_fault=fault,
                            development_score=objective(outcome['development']['f1'], fault))

    def f1(name):
        return scored[name]['development']['f1']

    def fault_metrics(name):
        fault = scored[name]['development_fault']
        return fault['median_apfd'], fault['detection_rate_at_budget']

    def selection_key(name):
        return (scored[name]['development_score'], f1(name), *fault_metrics(name),
                scored[name]['development']['average_precision'], -scored[name]['feature_columns'])

    winner = max(eligible, key=selection_key)
    f1_leader = max(eligible, key=f1)
    fault_leader = max(eligible, key=lambda name: (*fault_metrics(name), f1(name)))
    tested = list(dict.fromkeys((winner, f1_leader, fault_leader, 'mudelta_static_no_ast')))
    test_orders = {}
    _, y, known = holdout
    for name in tested:
        config = models[name]
        outcome, model = fit(*config)
        scores = prediction(model, config, test_cases)
        aligned_scores = np.concatenate(list(scores.values()))
        scored[name]['holdout'] = ablation.classifier_metrics(y[known], aligned_scores[known], outcome['threshold'])
        test_orders[name] = rank(scores)
    test_scores = score_split(manifest, archive, evidence, test_cases, test_orders)
    for name in tested:
        scored[name]['holdout_fault'] = test_scores['methods'][name]
    scored['random'] = dict(
        holdout=ablation.random_classifier(dev, holdout, previous['seed']),
        development_fault=dev_scores['methods']['random'], holdout_fault=test_scores['methods']['random'])
    result = dict(
        observation_sha256=digest, xgboost=ablation.xgboost_version, seed=previous['seed'],
        budget=BUDGET, repeats=REPEATS, min_child_weight=WEIGHT, excluded_static_groups=['ast'],
        tied_scores='Preserve candidate order from the frozen plan.',
        null_trigger_outcome='Count as a miss.',
        selection='Maximize 0.5 * development F1 + 0.25 * confirmed median APFD + 0.25 * confirmed detection rate at k=100.',
        splits=previous['splits'], fault_coverage={
            'development': {key: dev_scores[key] for key in ('registered','qualified')},
            'holdout': {key: test_scores[key] for key in ('registered','qualified')}},
        eligible=len(eligible), winner=winner, f1_leader=f1_leader, fault_leader=fault_leader,
        top10=sorted(eligible, key=selection_key, reverse=True)[:10],
        candidates=scored)
    ablation.save(OUTPUT, result)
    print(json.dumps({key: result[key] for key in ('fault_coverage', 'eligible', 'winner', 'f1_leader', 'fault_leader', 'top10')}))
    print(json.dumps({name: scored[name] for name in [*tested, 'random']}))


if __name__ == '__main__':
    main()
