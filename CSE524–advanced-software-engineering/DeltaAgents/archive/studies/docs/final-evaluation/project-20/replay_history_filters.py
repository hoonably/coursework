"""Re-score the matched local-source history ablation from archived native executions."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "test-reserve"))
from study import MODELS, cases
from publish import score_filters
from run_proposal_50 import references


def read_bundle(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    local = read_bundle(HERE.parent / "graph-50/native-receipts.json.gz")["models"]
    without = read_bundle(HERE / "history-filter-observations.json.gz")
    sample = cases()
    with_history = {
        m: {r["post"]: r["native"] for r in local[m + "/archived_local"]} for m in MODELS
    }
    totals = {m: Counter() for m in MODELS}
    for m in MODELS:
        if set(without[m]) != {c["post"] for c in sample}:
            raise ValueError(f"Incomplete no-history archive for {m}")
    for c in sample:
        _, _, pre, post, _ = references(c)
        for m in MODELS:
            a, b = without[m][c["post"]], with_history[m][c["post"]]
            if a["tests"].keys() != b["tests"].keys():
                raise ValueError(f"Mutant choices differ for {m}/{c['post']}")
            if any(len(set(a["tests"][k])) != len(a["tests"][k]) or
                   len(a["tests"][k]) != len(set(b["tests"][k])) for k in a["tests"]):
                raise ValueError(f"Test budgets differ for {m}/{c['post']}")
            old, new = (score_filters(pre, post, run) for run in (a, b))
            if old["relevant_selected"] != new["relevant_selected"]:
                raise ValueError(f"Selected positives differ for {m}/{c['post']}")
            totals[m].update(selected=new["relevant_selected"], without=old["relevant_observed"],
                             with_history=new["relevant_observed"])
    for m, n in totals.items():
        print(f"{m}: without history {n['without']}, with history {n['with_history']}, "
              f"selected positives {n['selected']}")


if __name__ == "__main__":
    main()
