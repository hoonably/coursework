"""Score saved one-test choices only after selection has finished."""
from collections import defaultdict
import csv

from run import HERE, load, save, sha

OUT = HERE.parent/"results/functional-contracts"


def main():
    evidence = load(OUT/"test-choices.json")
    if evidence["cases_sha256"] != sha(HERE/"cases.json") or evidence["selector_sha256"] != sha(HERE/"pick_test.py"):
        raise ValueError("Frozen contract or selector code changed")
    labels = defaultdict(dict)
    with (OUT/"contract-applicability.csv").open() as file:
        for row in csv.DictReader(file):
            if row["bank"] == "first":
                labels[row["case"]][row["test"]] = row["original_status"]
    incremental = defaultdict(set)
    with (OUT/"changed-candidates.csv").open() as file:
        for row in csv.DictReader(file):
            if row["shared_contracts"] == "pass" and row["first"] == "fail":
                for test in row["first_hits"].split("|"):
                    incremental[row["case"],test].add((row["file"],row["line"]))
    control_receipt = load(OUT/"test-choice-controls.json")
    if control_receipt["original_choices_sha256"] != sha(OUT/"test-choices.json"):
        raise ValueError("Control choices do not match the main experiment")
    controls = {r["case"]: r for r in control_receipt["choices"]}
    records = []
    for row in evidence["choices"]:
        case = row["case"]
        if set(row["test_menu"]) != labels[case].keys():
            raise ValueError("Mismatched task menu")
        target = [t for t,y in labels[case].items() if y == "newly_satisfied"]
        record = {"case": case, "target": target, "menu": len(row["test_menu"]),
                  "uniform_expected_hit": len(target)/len(row["test_menu"])}
        policies = {m: row[m] for m in ("lexical", "model")}
        policies.update({m: controls[case][m] for m in ("literal_flag", "no_patch_model")})
        for method, t in policies.items():
            record[method] = {"picked": t, "hit": t in target, "extra_source_lines": len(incremental[case,t])}
        records.append(record)
    if len(records) != len(labels) or len({r["case"] for r in records}) != len(records):
        raise ValueError("Incomplete test choices")
    summary = {"commits": len(records), "commits_with_a_target": sum(bool(r["target"]) for r in records),
               "uniform_expected_hits": sum(r["uniform_expected_hit"] for r in records),
               "model_actual_hits": sum(r["model"]["hit"] for r in records),
               "lexical_actual_hits": sum(r["lexical"]["hit"] for r in records),
               "flag_control_hits": sum(r["literal_flag"]["hit"] for r in records),
               "no_patch_model_hits": sum(r["no_patch_model"]["hit"] for r in records),
               "input_tokens": sum(r["cost"]["input_tokens"] for r in evidence["choices"]),
               "scoring_seconds": sum(r["cost"]["seconds"] for r in evidence["choices"]),
               "load_seconds": evidence["load_seconds"], "total_seconds": evidence["total_seconds"],
               "receipts_sha256": sha(OUT/"test-choices.json"), "results": records}
    save(OUT/"test-choice-scores.json", summary)
    print({k:v for k,v in summary.items() if k != "results"})
    for r in records:
        if r["target"]:
            print(r)


if __name__ == "__main__":
    main()
