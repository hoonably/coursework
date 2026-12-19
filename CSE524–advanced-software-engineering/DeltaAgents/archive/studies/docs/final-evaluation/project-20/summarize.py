"""Summarize the selected project cases from the archived full-cohort runs."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
ROOT = HERE.parents[2]
PROJECTS = {"coreutils-18": "Coreutils", "commons-csv-16": "Commons CSV",
            "commons-cli-expansion": "Commons CLI"}


def load(path):
    return json.loads(path.read_text())


def table(columns, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (columns, ["---"] * len(columns), *rows))


def main():
    sample = load(HERE / "commits.json")
    ids = {c["post"] for c in sample}
    cohort = {c["post"]: c for c in load(ROOT / "datasets/cohort-50/manifest.json")["cases"]}
    assert len(ids) == len(sample) == 20
    assert all(c == cohort[c["post"]] for c in sample)
    model_labels = {"qwen8": "Qwen3-8B", "sol": "GPT-6.2 Sol (Low)"}
    graph = load(EVAL / "graph-50/native-results.json")["methods"]
    ranks = load(EVAL / "graph-50/model-results.json")["per_commit"]
    schedules = load(EVAL / "fixed-filter-50/results.json")["cases"]
    scheduled = set()
    native_rows, rank_rows, fixed_rows = [], [], []
    confirmed = sum(ranks[u]["methods"]["distance"]["positives"] for u in ids)
    for model, rank_key in (("qwen8", "qwen"), ("sol", "sol")):
        for mode, arm, label in (("archived_local", "control", "Local"),
                                 ("compiler_paths", "graph", "Local + compiler paths")):
            cases = [r for r in graph[f"{model}/{mode}"]["cases"] if r["post"] in ids]
            assert {c["post"] for c in cases} == ids and len(cases) == len(ids)
            n = Counter()
            costs = Counter()
            for row in cases:
                n.update(row["native"])
                costs.update(row["costs"])
            scheduled.add(n["scheduled"])
            tokens = sum(costs[f"{stage}_input_tokens"] for stage in ("select", "filter", "feedback"))
            native_rows.append([model_labels[model], label,
                                f'{n["relevant_observed"]}/{n["relevant_selected"]}',
                                f'{n["bad_reuse"]}/{n["known_skipped"]:,} ({n["bad_reuse"]/n["known_skipped"]:.2%})',
                                f"{tokens:,}", f'{costs["stage_seconds"]/60:.1f} min'])
            r = [ranks[u]["methods"][f"{rank_key}_{arm}"] for u in ids]
            early = mean(c["aur"] for c in r if c["aur"] is not None)
            hits = [sum(rank <= k for c in r for rank in c["positive_ranks"]) for k in (5, 10, 20, 50)]
            rank_rows.append([model_labels[model], label, f"{early:.1%}", *hits])

    fixed = [c for c in schedules if c["uid"] in ids]
    assert {c["uid"] for c in fixed} == ids and len(fixed) == len(ids)
    for name, arm in (("Patch overlap", "lexical"), ("Fixed test-ID order", "hash_only"),
                      ("Qwen3-8B filter", "qwen8_code"), ("Parent kill/reach", "kill_reach")):
        n = Counter()
        for case in fixed:
            n.update(case["arms"][arm])
        scheduled.add(n["scheduled"])
        fixed_rows.append([name, f'{n["observed_witness_pairs"]}/{n["witness_pairs"]}',
                           f'{n["relevant_observed"]}/{n["relevant_selected"]}',
                           f'{n["bad_reuse"]}/{n["known_skipped"]:,} ({n["bad_reuse"]/n["known_skipped"]:.2%})'])
    budget, = scheduled
    print("# Project comparison on 20 selected commits\n")
    print("The [final report](../../final.pdf) compares [shared file-level test rankings](test-reserve/README.md) on the 20 study commits. The tables below show the earlier upstream and baseline experiments on the same commits.\n")
    print("Cases were chosen after inspecting the original results for differences in discovery, ranking, or cached-outcome reuse. Upstream results retain the feedback available before each evaluated commit.\n")
    print(f'{sum(c["size"] for c in sample):,} candidate mutants · {confirmed} confirmed positives · {budget:,} scheduled mutant–test pairs per condition\n')
    print("## Test execution and rolling feedback\n")
    print(table(["Model", "Context", "Found / selected positives", "Wrong reuse", "Input tokens", "Stage time"], native_rows))
    print("\nStage time sums measured stages for the selected commits. It excludes graph compilation and model startup.\n")
    print("With each model’s local choices held fixed, adding parent test history and earlier feedback to the filter changed observed discoveries from 15 to 17 (Qwen, 20 selected positives) and from 24 to 24 (Sol, 24 selected positives). After dataset setup, run `python docs/final-evaluation/project-20/replay_history_filters.py` to re-score those native observations.\n")
    print("## Independent ranking\n")
    print(f"Hit counts are out of {confirmed} confirmed positives. Mean Recall@1–20 weights each commit with confirmed positives equally.\n")
    print(table(["Model", "Context", "Mean Recall@1–20", "Hits@5", "Hits@10", "Hits@20", "Hits@50"], rank_rows))
    print("\n## Earlier fixed-mutant controls\n")
    print(table(["Schedule", "Witness pairs", "Distinct mutants found", "Wrong reuse"], fixed_rows))
    faults = load(HERE / "fault-results.json")
    print("\n## Historical fault revelation\n")
    print("Verified triggers on 17 of the 20 commits. Each ranking uses 100 test-selection repetitions and up to 100 mutant inspections. Bounds reflect unresolved trigger outcomes.\n")
    fault_rows = []
    for model, key in (("qwen8", "qwen"), ("sol", "sol")):
        for arm, label in (("control", "Local"), ("graph", "Local + compiler paths")):
            score = faults[f"{key}_{arm}"]
            assert (score["registered_commits"], score["reproduced_commits"]) == (20, 17)
            values = score["reproduced"]
            ranges = ["–".join(f"{p:.1%}" for p in values[m])
                      for m in ("detection_rate_at_budget", "median_apfd")]
            fault_rows.append([model_labels[model], label, *ranges])
    print(table(["Model", "Context", "Detection at 100", "Median APFD@100"], fault_rows))
    print("\nRun `python3 docs/final-evaluation/project-20/replay_faults.py` to recompute the fault replay.")
    print("\n## Selected commits\n")
    print(table(["Project", "Case", "Commit"], [(PROJECTS[c["project"]], c["case"], c["post"]) for c in sample]))
    print("\nRun `python3 docs/final-evaluation/project-20/summarize.py` from the repository root to regenerate the tables from the pinned commit list.")


if __name__ == "__main__":
    main()
