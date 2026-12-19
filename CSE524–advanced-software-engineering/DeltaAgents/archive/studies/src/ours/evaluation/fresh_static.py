import argparse
import json
from pathlib import Path
import random
import statistics

from .mudelta import commit_split, evaluate_commit, read_rows, train


def classification(rows, scores, threshold):
    positives = sum(row["relevant"] for row in rows)
    selected = [row for row, score in zip(rows, scores, strict=True) if score >= threshold]
    true_positives = sum(row["relevant"] for row in selected)
    return {
        "precision": true_positives / len(selected) if selected else 0.0,
        "recall": true_positives / positives,
        "predicted_positive": len(selected),
        "true_positive": true_positives,
    }


def compare(dataset, tools_dir):
    threshold, budget, repeats, seed, min_child_weight = 0.1, 100, 100, 2021, 0.5
    history, test = commit_split(dataset)
    predictor, training = train(dataset, history, seed, 50, tools_dir, min_child_weight=min_child_weight)
    seed_generator = random.Random(seed)
    historical_counts = []
    for commit in history:
        rows = list(read_rows(dataset / f"{commit['id']}.jsonl"))
        historical_counts.append({"commit": commit["id"], "mutants": len(rows),
                                  "relevant_mutants": sum(row["relevant"] for row in rows)})
    comparisons = []
    for commit in test:
        rows = list(read_rows(dataset / f"{commit['id']}.jsonl"))
        scores = predictor(rows)
        commit_seed = seed_generator.getrandbits(64)
        random_scores = random.Random(commit_seed)
        random_metrics = [
            classification(rows, [random_scores.random() for _ in rows], threshold)
            for _ in range(repeats)
        ]
        metrics = {
            "random": {key: statistics.fmean(metric[key] for metric in random_metrics)
                       for key in ("precision", "recall")},
            "static_only": classification(rows, scores, threshold),
        }
        runs = evaluate_commit(
            rows, scores, commit["fault_revealing_tests"], repeats, budget, commit_seed
        )
        for method, run_key in (("random", "random"), ("static_only", "mudelta")):
            fault_curves = [curve for _, curve in runs[run_key]]
            metrics[method]["fault_apfd_median"] = statistics.median(
                sum(curve) / budget for curve in fault_curves
            )
            metrics[method]["fault_detected_runs"] = sum(bool(curve[-1]) for curve in fault_curves)
        fault_tests = set(commit["fault_revealing_tests"])
        comparisons.append({
            "commit": commit["id"], "mutants": len(rows),
            "relevant_mutants": sum(row["relevant"] for row in rows),
            "fault_killing_mutants": sum(bool(fault_tests.intersection(row["kills"])) for row in rows),
            "static_score_min": float(min(scores)), "static_score_max": float(max(scores)),
            "methods": metrics,
        })
    return {
        "dataset": str(dataset), "threshold": threshold, "budget": budget, "repeats": repeats,
        "seed": seed, "min_child_weight": min_child_weight,
        "history": historical_counts,
        "training": training,
        "held_out": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare Random and Static-only on the new CoREBench commits.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.dataset, Path(__file__).resolve().parents[1] / "lib" / "model-tools")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()