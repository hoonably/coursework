"""Train a MuDelta-style ranker from extracted features and replay the paper's simulations."""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def commit_split(dataset):
    commits = json.loads((dataset / "commits.json").read_text(encoding="utf-8"))
    ids = [commit["id"] for commit in commits]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Expected at least two commits with distinct IDs")
    if any(Path(key).name != key or not key.isalnum() for key in ids):
        raise ValueError("Commit IDs must be alphanumeric")
    ordered = sorted(commits, key=lambda commit: (commit["timestamp"], commit["id"]))
    test_size = math.ceil(len(ordered) * 0.2)
    return ordered[:-test_size], ordered[-test_size:]


class InsufficientHistory(ValueError):
    """Historical labels cannot support the classifier's train/validation split."""


def train(dataset, history, seed, patience, tools_dir, *, min_child_weight=1, stratify=False):
    if tools_dir.is_dir():
        sys.path.insert(0, str(tools_dir))
    import numpy as np
    from xgboost import XGBClassifier

    def history_rows():
        for commit in history:
            for row in read_rows(dataset / f'{commit["id"]}.jsonl'):
                if row["relevant"] is not None:
                    yield row

    # Inspect the schema and count first, then allocate one compact training matrix.
    numerical = set()
    categorical = {"TypeAstParent": set(), "TypeMutant": set()}
    count = 0
    for row in history_rows():
        count += 1
        for name, value in row["features"].items():
            if name in categorical:
                if value is not None:
                    categorical[name].add(str(value))
            else:
                numerical.add(name)
    if count < 2:
        raise InsufficientHistory("Expected at least two historical mutants")
    numeric_names = sorted(numerical)
    categories = {
        name: ({value: i for i, value in enumerate(sorted(values), 1)}, max(1, len(values).bit_length()))
        for name, values in categorical.items()
    }
    width = len(numeric_names) + sum(bits for _, bits in categories.values())

    def encode(row, features):
        for i, name in enumerate(numeric_names):
            value = features.get(name)
            row[i] = np.nan if value is None else float(value)
        offset = len(numeric_names)
        for name, (codes, bits) in categories.items():
            code = codes.get(str(features.get(name)), 0)
            for bit in range(bits):
                row[offset + bit] = (code >> bit) & 1
            offset += bits

    matrix = np.empty((count, width), dtype=np.float32)
    labels = np.empty(count, dtype=np.uint8)
    for i, row in enumerate(history_rows()):
        encode(matrix[i], row["features"])
        labels[i] = bool(row["relevant"])
    order = np.random.default_rng(seed).permutation(count)
    if stratify:
        by_label = [order[labels[order] == value] for value in (0, 1)]
        if any(len(group) == 0 for group in by_label):
            raise InsufficientHistory("History must contain both relevance labels")
        if min(map(len, by_label)) == 1:
            training, validation = order, order[:0]
        else:
            splits = [min(len(group) - 1, math.ceil(len(group) * 0.2)) for group in by_label]
            validation = np.concatenate([group[:n] for group, n in zip(by_label, splits, strict=True)])
            training = np.concatenate([group[n:] for group, n in zip(by_label, splits, strict=True)])
    else:
        validation = order[:math.ceil(count * 0.2)]
        training = order[len(validation):]
        if len(set(labels[training])) != 2 or len(set(labels[validation])) != 2:
            raise InsufficientHistory("Training and validation must each contain both relevance labels")
    training_rows = matrix[training]
    numerical_slice = slice(0, len(numeric_names))
    # Ignore missing values when fitting. Keep them missing for XGBoost.
    minima = np.fmin.reduce(training_rows[:, numerical_slice], axis=0)
    maxima = np.fmax.reduce(training_rows[:, numerical_slice], axis=0)
    minima = np.nan_to_num(minima)
    scales = np.nan_to_num(maxima - minima)
    scales[scales == 0] = 1

    def normalize(values):
        values[:, numerical_slice] -= minima
        values[:, numerical_slice] /= scales
        return values

    model = XGBClassifier(
        objective="binary:logistic", eval_metric="aucpr", n_estimators=3000 if len(validation) else 100,
        max_depth=10, tree_method="hist", n_jobs=1, random_state=seed, min_child_weight=min_child_weight,
        early_stopping_rounds=patience if len(validation) else None,
    )
    eval_set = [(normalize(matrix[validation]), labels[validation])] if len(validation) else None
    model.fit(normalize(training_rows), labels[training], eval_set=eval_set, verbose=False)

    def predict(rows):
        values = np.empty((len(rows), width), dtype=np.float32)
        for i, row in enumerate(rows):
            encode(values[i], row["features"])
        return model.predict_proba(normalize(values))[:, 1]

    training_info = {"best_iteration": model.best_iteration if len(validation) else None,
                     "train_mutants": len(training),
                     "validation_mutants": len(validation), "feature_columns": width}
    if stratify:
        training_info["boosting_rounds"] = model.get_booster().num_boosted_rounds()
    return predict, training_info


def subsuming_masks(masks):
    # Identical kill sets subsume one another. Keep all such mutants in the metric.
    counts = {}
    for mask in masks:
        if mask:
            counts[mask] = counts.get(mask, 0) + 1
    minimal = {}
    for mask in sorted(counts, key=int.bit_count):
        if not any(candidate & mask == candidate for candidate in minimal):
            minimal[mask] = counts[mask]
    return minimal


def evaluate_commit(rows, scores, fault_tests, repeats, budget, seed, ranking_metrics=None):
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate mutant IDs in a commit")
    kill_sets = [tuple(sorted(set(row["kills"]))) for row in rows]
    test_ids = sorted(set(fault_tests).union(test for kills in kill_sets for test in kills))
    test_bits = {name: 1 << i for i, name in enumerate(test_ids)}
    masks = [sum(test_bits[test] for test in kills) for kills in kill_sets]
    minimal = subsuming_masks(mask for row, mask in zip(rows, masks) if row["relevant"])
    if not minimal:
        raise ValueError("rMS* requires at least one killable relevant mutant in each test commit")
    target_count = sum(minimal.values())
    target_by_test = {}
    for mask, weight in minimal.items():
        remaining = mask
        while remaining:
            bit = remaining & -remaining
            target_by_test.setdefault(bit, []).append((mask, weight))
            remaining ^= bit
    fault_mask = sum(test_bits[test] for test in set(fault_tests))
    ranked = sorted(range(len(rows)), key=lambda i: (-scores[i], ids[i]))
    random_candidates = [i for i, row in enumerate(rows) if row["in_changed_component"]]
    if not random_candidates:
        raise ValueError("Random requires mutants in at least one changed component")

    relevant_count = sum(row["relevant"] for row in rows)

    def record_top_k(method, order):
        selected = order[:budget]
        true_positives = sum(rows[i]["relevant"] for i in selected)
        ranking_metrics[method].append(
            (true_positives / len(selected), true_positives / relevant_count)
        )

    def simulate(order, tests_rng):
        killed = set()
        revealed = False
        found = 0
        chosen = 0
        rms_curve, fault_curve = [], []
        for i in order:
            if masks[i] & chosen:
                continue
            if kill_sets[i]:
                bit = test_bits[tests_rng.choice(kill_sets[i])]
                chosen |= bit
                revealed |= bool(bit & fault_mask)
                for mask, weight in target_by_test.get(bit, ()):
                    if mask not in killed:
                        killed.add(mask)
                        found += weight
            rms_curve.append(found / target_count)
            fault_curve.append(float(revealed))
            if len(rms_curve) == budget:
                break
        rms_curve.extend([found / target_count] * (budget - len(rms_curve)))
        fault_curve.extend([float(revealed)] * (budget - len(fault_curve)))
        return rms_curve, fault_curve

    runs = {"random": [], "mudelta": []}
    seeds = random.Random(seed)
    if ranking_metrics is not None:
        record_top_k("mudelta", ranked)
    for _ in range(repeats):
        repeat_seed = seeds.getrandbits(64)
        order = random_candidates.copy()
        random.Random(repeat_seed).shuffle(order)
        if ranking_metrics is not None:
            record_top_k("random", order)
        runs["random"].append(simulate(order, random.Random(repeat_seed)))
        runs["mudelta"].append(simulate(ranked, random.Random(repeat_seed)))
    return runs


def run(dataset, output, repeats, budget, seed, patience, tools_dir):
    history, held_out = commit_split(dataset)
    predict, training_info = train(dataset, history, seed, patience, tools_dir)
    from sklearn.metrics import auc, precision_recall_curve, precision_recall_fscore_support, roc_auc_score

    label_pool, score_pool = [], []
    curves = {"random": [], "mudelta": []}
    ranking_metrics = {"random": [], "mudelta": []}
    seed_generator = random.Random(seed)
    for commit in held_out:
        rows = list(read_rows(dataset / f'{commit["id"]}.jsonl'))
        if not rows:
            raise ValueError(f'No mutants in test commit {commit["id"]}')
        scores = predict(rows)
        label_pool.extend(int(row["relevant"]) for row in rows)
        score_pool.extend(float(score) for score in scores)
        runs = evaluate_commit(
            rows, scores, commit["fault_revealing_tests"], repeats, budget, seed_generator.getrandbits(64),
            ranking_metrics=ranking_metrics,
        )
        for method, method_runs in runs.items():
            curves[method].extend(method_runs)
    precision, recall, f1, _ = precision_recall_fscore_support(
        label_pool, [score >= 0.1 for score in score_pool], average="binary", zero_division=0,
    )
    pr_precision, pr_recall, _ = precision_recall_curve(label_pool, score_pool)
    report = {
        "dataset": str(dataset), "seed": seed, "repeats_per_commit": repeats,
        "budget": budget, "early_stopping_rounds": patience,
        "historical_commits": [commit["id"] for commit in history],
        "test_commits": [commit["id"] for commit in held_out], "training": training_info,
        "rq1": {"roc_auc": roc_auc_score(label_pool, score_pool) if len(set(label_pool)) == 2 else None,
                "pr_auc": auc(pr_recall, pr_precision), "precision": precision, "recall": recall, "f1": f1},
        "methods": {}, "mudelta_vs_random": {},
    }
    from scipy.stats import mannwhitneyu

    for method, method_runs in curves.items():
        result = report["methods"][method] = {}
        precision_at_k, recall_at_k = zip(*ranking_metrics[method])
        result["top_k"] = {"k": budget, "precision": statistics.fmean(precision_at_k),
                           "recall": statistics.fmean(recall_at_k)}
        for index, metric in enumerate(("rms_star", "fault_revelation")):
            metric_runs = [pair[index] for pair in method_runs]
            result[metric] = {
                "mean_curve": [statistics.fmean(values) for values in zip(*metric_runs)],
                "median_curve": [statistics.median(values) for values in zip(*metric_runs)],
                "median_apfd": statistics.median(statistics.fmean(curve) for curve in metric_runs),
            }
    for index, metric in enumerate(("rms_star", "fault_revelation")):
        mudelta_apfd = [statistics.fmean(pair[index]) for pair in curves["mudelta"]]
        random_apfd = [statistics.fmean(pair[index]) for pair in curves["random"]]
        comparison = mannwhitneyu(mudelta_apfd, random_apfd, alternative="two-sided")
        report["mudelta_vs_random"][metric] = {
            "mann_whitney_p": float(comparison.pvalue),
            "vargha_delaney_a12": float(comparison.statistic) / (len(mudelta_apfd) * len(random_apfd)),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--tools", type=Path,
                        default=Path(__file__).resolve().parents[1] / "lib" / "model-tools")
    args = parser.parse_args()
    if min(args.repeats, args.budget, args.patience) < 1:
        parser.error("Repeats, budget and patience must be positive")
    run(args.dataset, args.output, args.repeats, args.budget, args.seed, args.patience, args.tools)


if __name__ == "__main__":
    main()
