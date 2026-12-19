"""Reproduce the main table's stage times from the archived 20-commit study.

Native time sums elapsed build/test durations for each commit. Inference time is
the cohort-wide span of parallel requests. Their sum excludes other scheduling
and preprocessing costs and is not the measured elapsed time of a campaign.
Run with Python 3 from any directory; no datasets need to be unpacked.
"""

import gzip
import hashlib
import json
from math import fsum
from pathlib import Path

HERE = Path(__file__).resolve().parent
INDIVIDUAL = HERE.parents[3] / "reproduction/main/parent-evidence"
ROWS = {
    "hash_only": "Fixed hash",
    "kill_reach": "Parent kill/reach",
    "lexical": "Group overlap",
    "individual_overlap": "Individual overlap",
    "retrieval": "REPiR-style retrieval",
    "qwen8_code": "Qwen | Score test groups per mutant",
    "qwen8_only": "Qwen | One list per file",
    "qwen8_status": "Qwen | One list per mutant",
    "sol_groups": "Sol  | Score test groups per mutant",
    "sol_only": "Sol  | One list per file",
    "sol_status": "Sol  | One list per mutant",
}


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def repeat_span(run, keys, commits):
    """Bind the fresh timing summary to the original study's request inventory."""
    keys = list(keys)
    digest = hashlib.sha256(("\n".join(sorted(keys)) + "\n").encode()).hexdigest()
    if (len(set(keys)) != len(keys) or len(keys) != run["requests"]
            or digest != run["request_keys_sha256"]
            or {key.split("-", 1)[0] for key in keys} != commits):
        raise ValueError(f"Timing repeat request inventory mismatch for {run['runner']}")
    return run["last_batch_finished_unix"] - run["first_batch_started_unix"]


def stage_times():
    """Map policy keys to unrounded (inference, native, total) seconds."""
    commits = {c["post"] for c in load(HERE.parent / "commits.json")}
    shared = load(HERE / "results.json")
    matched = load(HERE / "matched-results.json")
    budgets = {c["commit"]: c["native"]["qwen8_only"]["scheduled"] for c in shared["cases"]}
    if set(budgets) != commits or len(commits) != 20 or sum(budgets.values()) != 14038:
        raise ValueError("Unexpected main-table cohort or budget")

    def check_budget(by_commit):
        if {uid: metrics["scheduled"] for uid, metrics in by_commit.items()} != budgets:
            raise ValueError("Native schedules do not cover the same per-commit budgets")

    for published, field, arms in [
        (shared, "native", ["hash_only", "kill_reach", "lexical", "qwen8_code", "qwen8_only", "sol_only"]),
        (matched, "arms", ["individual_overlap", "retrieval", "sol_groups"]),
    ]:
        for arm in arms:
            check_budget({c["commit"]: c[field][arm] for c in published["cases"]})

    # Four policies' native runs were originally archived in a larger collection.
    fixed = load(HERE.parents[3] / "reproduction/main/filter-receipts.json.gz")
    native = {
        arm: fsum(fixed[uid]["arms"][arm]["native_wall_seconds"] for uid in commits)
        for arm in ("hash_only", "kill_reach", "lexical", "qwen8_code")
    }
    native.update(matched["native_seconds"])
    for arm in ("qwen8_only", "sol_only"):
        native[arm] = shared["native_seconds"][arm]

    inference = {arm: 0.0 for arm in ("hash_only", "kill_reach", "lexical", "individual_overlap", "retrieval")}
    for model in ("qwen8", "sol"):
        shared_usage = shared["registration"]["usage"][model]
        if shared_usage["requests"] != 171:
            raise ValueError("Shared timing must cover all 171 request packets")
        inference[model + "_only"] = shared_usage["wall_span_seconds"]
        filename = "qwen-full-native-status.json" if model == "qwen8" else "full-native-status.json"
        individual = load(INDIVIDUAL / filename)
        cases = {uid: c["status"] for uid, c in individual["commits"].items()}
        check_budget(cases)
        native[model + "_status"] = fsum(c["native_wall_sum_seconds"] for c in cases.values())
        if model == "qwen8":
            usage = individual["usage"]
            if usage["reused_requests"] or usage["requests"] != 1918 or usage["fresh_requests"] != 1918:
                raise ValueError("Qwen individual timing must cover every request")
            inference["qwen8_status"] = usage["fresh_wall_seconds"]

    repeats = load(HERE / "timing-repeats.json")["runs"]
    original = load(HERE / "matched-controls.json.gz")
    for arm, model in [("qwen8_code", "qwen"), ("sol_groups", "sol")]:
        inference[arm] = repeat_span(repeats[arm], original[model], commits)
    original_individual = load(INDIVIDUAL / "full-native-receipts.json.gz")
    keys = [r["key"] for r in original_individual["grades"]]
    inference["sol_status"] = repeat_span(repeats["sol_status"], keys, commits)

    times = {}
    for arm, seconds in native.items():
        times[arm] = (inference[arm], seconds, inference[arm] + seconds)
    return times


if __name__ == "__main__":
    times = stage_times()
    print(f"{'Policy':26} {'Inference (s)':>14} {'Native sum (s)':>14} {'Stage total (s)':>15}")
    for policy, label in ROWS.items():
        cells = ["--" if s is None else f"{s:,.1f}" for s in times[policy]]
        print(f"{label:26} {cells[0]:>14} {cells[1]:>14} {cells[2]:>15}")
