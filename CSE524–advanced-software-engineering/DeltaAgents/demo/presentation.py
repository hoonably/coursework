"""Reconstruct the report's CLI-37 file-level ranking for the presentation."""

import gzip
import json
import sys
import tarfile
from pathlib import Path

from evidence import ROOT

sys.path.insert(0, str(ROOT / "src/ours/qwen_sweep"))
try:
    from blind_order import key, ordered_tests
finally:
    sys.path.pop(0)

MAIN = ROOT / "reproduction/main"
STUDY = MAIN / "project-20/test-reserve"


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def cli37_presentation(case):
    commit = case["child_commit"]
    test = case["default_test"]
    file = case["mutation"]["file"]
    reference = next(row for row in case["tests"] if row["id"] == test)
    with tarfile.open(MAIN / "observations.tar.gz") as observations:
        plan = json.load(observations.extractfile(case["sources"]["plan"]))
        parent = json.load(observations.extractfile(case["sources"]["initial_parent"]))
        labels = json.load(observations.extractfile(case["sources"]["witnesses"]))

    filter_receipt = read_gzip(MAIN / "filter-receipts.json.gz")[commit]
    selected = filter_receipt["chosen"]
    sites = {row["id"]: row for row in plan["candidates"]}
    files = sorted({sites[mutant]["file"] for mutant in selected})
    file_mutants = [sites[mutant] for mutant in selected if sites[mutant]["file"] == file]
    shown_mutants = [row for row in file_mutants if labels[row["id"]]["relevant"] is True]
    tests = sorted(
        (test for test, outcome in parent["original"].items() if outcome is not None),
        key=lambda name: key("reserve-packet/" + name),
    )
    file_number = files.index(file)
    receipts = read_gzip(STUDY / "model-grades.json.gz")["sol"]["rows"]
    digits = {row["key"]: row["answer"]["grades"] for row in receipts}
    scores = {}
    packet = {}
    for start in range(0, len(tests), 24):
        batch = digits[f"{commit}-{file_number}-{start}"]
        members = tests[start:start + 24]
        scores.update(zip(members, map(int, batch), strict=True))
        if test in members:
            packet = {"digits": batch, "index": members.index(test)}
    order = ordered_tests(tests, scores)
    budget = (len(order) + 3) // 4
    rank = order.index(test) + 1
    native = read_gzip(STUDY / "native.json.gz")[commit]["sol_only"]["observations"]
    if (len(order), budget, rank, len(shown_mutants)) != (314, 79, 3, 2):
        raise ValueError("CLI-37 presentation no longer matches the report's schedule")
    for mutant in file_mutants:
        if set(native["mutants"][mutant["id"]]["outcomes"]) != set(order[:budget]):
            raise ValueError("Shared schedule differs from the native run")
    archived = reference["reference"]
    if (not reference["witness"] or archived != reference["repeat"]
            or native["original"][test] != archived["child_original"]
            or native["mutants"][case["mutant_id"]]["outcomes"][test] != archived["child_mutant"]):
        raise ValueError("The archived Java outcomes disagree with the report's native run")

    def saved_rank(approach):
        schedule = filter_receipt["schedules"][approach][case["mutant_id"]]
        if len(schedule) != budget:
            raise ValueError(f"CLI-37 budget differs for {approach}")
        return schedule.index(test) + 1 if test in schedule else None

    results = json.loads((STUDY / "results.json").read_text())
    summary = next(row["native"] for row in results["cases"] if row["commit"] == commit)
    approaches = {"lexical": saved_rank("lexical"), "kill_reach": saved_rank("kill_reach"), "sol_only": rank}
    total_witnesses = summary["sol_only"]["witness_pairs"]
    comparison = []
    for approach, test_rank in approaches.items():
        row = summary[approach]
        if row["witness_pairs"] != total_witnesses or row["scheduled"] != budget * len(selected):
            raise ValueError(f"CLI-37 comparison differs in scope for {approach}")
        comparison.append({
            "approach": approach,
            "rank": test_rank,
            "witnesses": row["observed_witness_pairs"],
        })

    # Rows follow parent selection order. Columns follow the shared Sol schedule.
    matrix = [
        [i for i, name in enumerate(order[:budget]) if name in labels[mid]["witnesses"]]
        for mid in selected
    ]
    if sum(map(len, matrix)) != summary["sol_only"]["observed_witness_pairs"]:
        raise ValueError("Scheduled reference witnesses differ from the native total")

    trace = json.loads((Path(__file__).with_name("traces") / "cli37.json").read_text())
    mutation = case["mutation"]
    guard = trace["code"][str(mutation["line"])]
    column = mutation["column"] - next(
        len(line) - len(line.lstrip()) for line in mutation["context"].splitlines()
        if line.strip() == guard
    )
    if (trace["parent"] != case["parent_commit"] or trace["child"] != commit
            or trace["mutant"] != case["mutant_id"] or trace["test"] != test
            or trace["observed"] != archived
            or guard[column:column + len(mutation["original"])] != mutation["original"]
            or reference["input"]["parser_token"] not in trace["fixture"]["884"]):
        raise ValueError("Regenerate the CLI-37 trace with demo/capture_cli37.py")
    diff = next(row["diff"][:1200] for row in plan["diffs"] if row["file"] == file)
    if (trace["old"]["302"] not in diff
            or any(trace["code"][n] not in diff for n in ("308", "309", "310"))):
        raise ValueError("The displayed Java excerpt does not match the ranking input")
    if (case["parent_rank"] != selected.index(case["mutant_id"]) + 1
            or len(file_mutants) != len(selected)):
        raise ValueError("Unexpected CLI-37 mutant selection")
    return {
        "file": Path(file).name,
        "matrix": matrix,
        "testNames": [name.split("#")[-1] for name in order[:budget]],
        "code": trace["code"], "old": trace["old"], "fixture": trace["fixture"],
        "runs": trace["runs"],
        "candidates": len(sites),
        "fileMutants": len(file_mutants),
        "mutantRank": case["parent_rank"],
        "kills": case["parent_kills"],
        "guardColumn": column,
        "originalOperator": mutation["original"],
        "mutantOperator": mutation["replacement"],
        "test": test.split("#", 1)[1],
        "testClass": test.split("#", 1)[0].split(".")[-1],
        "token": reference["input"]["parser_token"],
        "nativeTestId": test,
        "nativeMutantId": case["mutant_id"],
        "rank": rank,
        "grade": scores[test],
        "packet": packet,
        "ranking": [
            {"rank": n, "name": order[n - 1].split("#")[1], "grade": scores[order[n - 1]]}
            for n in (1, 2, rank, budget, budget + 1)
        ],
        "budget": budget,
        "total": len(order),
        "outcomes": archived,
        "comparison": comparison,
        "totalWitnesses": total_witnesses,
    }
