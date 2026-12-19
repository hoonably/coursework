"""Sweep cached rank-fusion settings on development commits, then score selected settings."""
import argparse
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
import statistics

from cohort_data import save
from report_sol_rank_metrics import baseline
from run_sol_paired_rank import MERGES, score
from run_sol_sweep import RUN, cohorts
from score_sol_sweep import load


BUDGETS = (5, 10, 20, 50)
WEIGHTS = tuple(i / 20 for i in range(1, 20))
SMOOTHERS = (0, 2, 5, 10, 20, 50, 100)


@dataclass(frozen=True, order=True)
class Fusion:
    primary: str
    secondary: str
    family: str
    weight: float
    smoothing: int | None = None


def fusion_grid():
    for primary in ("distance", "static", "sol_xgb"):
        for merge in MERGES:
            secondary = "paired_" + merge
            for weight in WEIGHTS:
                yield Fusion(primary, secondary, "rank_sum", weight)
                for smoothing in SMOOTHERS:
                    yield Fusion(primary, secondary, "reciprocal", weight, smoothing)
            for quota in range(1, 10):
                yield Fusion(primary, secondary, "quota", quota)


def ranks_for(cases, data, matrix, stage):
    ranks = baseline(cases, data, matrix, stage)
    for merge in MERGES:
        rows = score("pair24", merge, cases, data)["rows"]
        ranks["paired_" + merge] = {row["post"]: row["ranked_ids"] for row in rows}
    return ranks


def merge_ranks(primary, secondary, config):
    if config.family == "quota":
        n = int(config.weight)
        # Remove duplicates, then fill any remaining Top-10 slots from the primary ranking.
        return list(dict.fromkeys(chain(primary[:10 - n], secondary[:n], primary)))

    primary_rank = {item: rank for rank, item in enumerate(primary, 1)}
    secondary_rank = {item: rank for rank, item in enumerate(secondary, 1)}
    weight = config.weight
    if config.family == "rank_sum":
        def priority(item):
            a, b = primary_rank[item], secondary_rank[item]
            return ((1 - weight) * a + weight * b, a)
    else:
        def priority(item):
            a, b = primary_rank[item], secondary_rank[item]
            k = config.smoothing
            return (-(1 - weight) / (k + a) - weight / (k + b), a)
    return sorted(primary, key=priority)


def evaluate(cases, ranks, data, primary, config=None):
    rows = []
    for case in cases:
        post = case["post"]
        ranking = ranks[primary][post]
        if config:
            ranking = merge_ranks(ranking, ranks[config.secondary][post], config)
        info = data[post]
        positives = {item for item, label in zip(info["ids"], info["y"], strict=True) if label == 1}
        rows.append({"case": case["case"], "project": case["project"], "post": post,
                     "positive_ranks": [pos for pos, item in enumerate(ranking, 1) if item in positives]})
    positions = [pos for row in rows for pos in row["positive_ranks"]]
    return {
        "commits": len(rows),
        "positives": len(positions),
        "hits_at": {str(k): sum(pos <= k for pos in positions) for k in BUDGETS},
        "mean_reciprocal_positive_rank": round(statistics.fmean(1 / pos for pos in positions), 7),
        "cases": rows,
    }


def selection_key(metrics, config):
    hits = metrics["hits_at"]
    return (hits["10"], metrics["mean_reciprocal_positive_rank"],
            hits["20"], hits["5"], hits["50"], config)


def summary(metrics):
    return {key: value for key, value in metrics.items() if key != "cases"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN / "change-context-v1/rank-fusion-sweep.json")
    args = parser.parse_args()
    cases = cohorts()
    data, matrix, _ = load(cases, ["24"])
    dev = [case for case in cases if case["split"] == "development"]
    final = [case for case in cases if case["split"] == "holdout"]
    dev_ranks = ranks_for(dev, data, matrix, "development")
    final_ranks = ranks_for(final, data, matrix, "holdout")

    scored = [(config, evaluate(dev, dev_ranks, data, config.primary, config))
              for config in fusion_grid()]
    scored.sort(key=lambda row: selection_key(row[1], row[0]), reverse=True)
    selected = {}
    for group in ("overall", "rank_sum", "reciprocal", "quota"):
        config, dev_scores = next(row for row in scored if group == "overall" or row[0].family == group)
        selected[group] = {
            "config": asdict(config),
            "development": dev_scores,
            "final": evaluate(final, final_ranks, data, config.primary, config),
        }

    report = {
        "status": "Offline exploratory re-evaluation. The existing final cohort has been previously viewed.",
        "selection_key": [
            "max development Top-10 hits", "max development mean reciprocal rank of confirmed positives",
            "max development Top-20 hits", "max development Top-5 hits", "max development Top-50 hits",
            "descending configuration tuple for otherwise identical metrics",
        ],
        "quota_parameter": "For family=quota, weight is the integer number of secondary-ranking slots.",
        "new_model_calls": 0,
        "baselines": {method: {"development": evaluate(dev, dev_ranks, data, method),
                               "final": evaluate(final, final_ranks, data, method)}
                      for method in dev_ranks},
        "grid": [{"config": asdict(config), "development": summary(metrics)} for config, metrics in scored],
        "selected": selected,
    }
    save(args.output, report)
    print(args.output)
    for group, row in selected.items():
        print(group, row["config"], row["development"]["hits_at"], row["final"]["hits_at"])


if __name__ == "__main__":
    main()
