"""Check the original fixed-pool cells against commit-level observations."""
import json
import re
import sys
import tarfile
from collections import defaultdict
from math import fsum
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
STUDY = HERE / "project-20/test-reserve"
SECTIONS = HERE / "fixed-tables"
ALL_CONTROLS = HERE.parent / "appendix/all_controls.tex"
sys.path.insert(0, str(STUDY))
from timing import ROWS, load, stage_times


def check_rows(path, expected, label_columns=1):
    lines = path.read_text().splitlines()
    actual = []
    for line in lines:
        if " & " in line and line.endswith(r"\\"):
            cells = line.split(" & ")[label_columns:]
            if cells and all(re.fullmatch(r"[\d.,()\s%$\\{}a-z]+", c) and re.search(r"\d", c) for c in cells):
                actual.append([re.findall(r"\d+(?:\.\d+)?", c.replace("{,}", "").replace(",", "")) for c in cells])
    if actual != expected:
        raise ValueError(f"{path.name}: table {actual} differs from replay {expected}")
    print(f"{path.name}: verified {len(actual)} rows")


def numeric_cells(items):
    return [[str(v)] for v in items]


def metrics(rows):
    positive = [r for r in rows.values() if r["witness_pairs"]]
    def total(field):
        return sum(row[field] for row in rows.values())
    recovered = total("observed_witness_pairs")
    assert len(rows) == 20 and len(positive) == 8 and total("scheduled") == 14038
    return [total("relevant_observed"), recovered, f'{100*recovered/total("witness_pairs"):.2f}',
            f'{100*mean(r["observed_witness_pairs"]/r["witness_pairs"] for r in positive):.2f}',
            f'{100*total("bad_reuse")/total("known_skipped"):.2f}']


def main():
    cohort = load(HERE / "manifest.json")["cases"]
    baseline = load(HERE / "filter-receipts.json.gz")
    shared = {c["commit"]: c["native"] for c in load(STUDY / "results.json")["cases"]}
    matched = {c["commit"]: c["arms"] for c in load(STUDY / "matched-results.json")["cases"]}
    commit_ids = {c["post"] for c in cohort}
    assert commit_ids == set(baseline) == set(shared) == set(matched)
    totals = defaultdict(lambda: [0]*6)
    with tarfile.open(HERE / "observations.tar.gz") as tar:
        for case in cohort:
            uid = case["post"]
            labels = json.load(tar.extractfile(case["path"] + "/labels.json"))
            fixed = shared[uid]["sol_only"]
            counts = [1,len(labels),sum(r["relevant"] is True for r in labels.values()),
                      len(baseline[uid]["chosen"]),fixed["relevant_selected"],fixed["witness_pairs"]]
            for key in (case["project"], "total"):
                totals[key] = [a+b for a,b in zip(totals[key],counts)]
    cohort_rows = []
    for project in ("coreutils-18", "commons-csv-16", "commons-cli-expansion", "total"):
        commits, candidates, confirmed, selected, confirmed_selected, witnesses = map(str, totals[project])
        cohort_rows.append([[commits], [candidates, confirmed], [selected, confirmed_selected], [witnesses]])
    check_rows(SECTIONS / "04_experimental_setup.tex", cohort_rows)
    rows = {}
    ablations = []
    times = stage_times()
    for model, prefix in (("qwen8","qwen-"),("sol","")):
        individual = HERE / "parent-evidence"
        def status(name):
            return {k:r["status"] for k,r in load(individual / name)["commits"].items()}
        rows[model+"_status"] = status(prefix+"full-native-status.json")
        rows[model+"_only"] = {k:r[model+"_only"] for k,r in shared.items()}
        masked_file = load(HERE / "file-diff-ablation" / (model+"-result.json"))
        masked_status = load(individual / (model+"-masked-full-native-status.json"))
        usage = masked_status["usage"]
        assert usage["requests"] == usage["fresh_requests"] == 1918 and not usage["reused_requests"]
        assert masked_file["usage"]["requests"] == 171
        for masked, inference, native_field, supplied in (
            (masked_file["commits"], masked_file["usage"]["wall_span_seconds"],
             "native_seconds", model+"_only"),
            ({uid: row["status"] for uid, row in masked_status["commits"].items()},
             usage["fresh_wall_seconds"], "native_wall_sum_seconds", model+"_status"),
        ):
            assert set(masked) == commit_ids
            masked_metrics = metrics(masked)
            supplied_metrics = metrics(rows[supplied])
            masked_total = inference + fsum(row[native_field] for row in masked.values())
            ablations.append([
                [str(masked_metrics[0]), str(supplied_metrics[0])],
                [masked_metrics[3], supplied_metrics[3]],
                [f"{masked_total:.1f}", f"{times[supplied][2]:.1f}"],
            ])
    control_rows = []
    for arm, label in ROWS.items():
        if arm not in rows:
            source = matched if arm in ("sol_groups","individual_overlap","retrieval") else shared
            rows[arm] = {k:r[arm] for k,r in source.items()}
        result = metrics(rows[arm])
        llm, _, total = times[arm]
        result.extend([f"{llm:.1f}" if llm else "0",f"{total:.1f}"])
        print(label, *result, sep=" | ")
        control_rows.append(numeric_cells(result[:2] + result[3:]))
    check_rows(ALL_CONTROLS, control_rows)
    native = load(STUDY / "native.json.gz")
    appendix = ALL_CONTROLS.read_text()
    for arm in ("kill_reach", "qwen8_only", "sol_only"):
        executions = mutants = killed = 0
        for uid in commit_ids:
            observation = (baseline[uid]["observations"][arm] if arm == "kill_reach"
                           else native[uid][arm]["observations"])
            original = observation["original"]
            for record in observation["mutants"].values():
                outcomes = record["outcomes"]
                executions += len(outcomes)
                mutants += 1
                killed += any(value is not None and original.get(test) is not None
                              and value != original[test] for test, value in outcomes.items())
        assert (executions, mutants) == (14038, 349)
        assert f"{killed} ({100*killed/mutants:.2f}\\%)" in appendix
    main_rows = []
    for arm in ("kill_reach", "lexical", "retrieval", "qwen8_code", "qwen8_only", "sol_groups", "sol_only"):
        result = metrics(rows[arm])
        main_rows.append(numeric_cells([result[0], result[3], f"{times[arm][2]:.1f}"]))
    check_rows(SECTIONS / "fixed_filters.tex", main_rows, label_columns=2)
    check_rows(SECTIONS / "06_discussion.tex", ablations, label_columns=2)


if __name__ == "__main__":
    main()
