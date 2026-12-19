"""Check the frozen paper against the per-commit exports. Standard library only."""
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "report/final"


def load(path):
    return json.loads((ROOT / path).read_text())


def cells(name):
    tex = (PAPER / "sections" / (name + ".tex")).read_text()
    for line in tex.splitlines():
        if "&" in line and line.endswith(r"\\"):
            plain = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line[:-2])
            yield [v.strip().replace(",", "") for v in plain.split("&")]


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: {actual} != {expected}")


def main():
    controls = load("src2/qwen-study/scores.json")
    sol_group = load("src2/results.json")["methods"]["group"]
    qwen = load("src2/qwen-conditional/results.json")
    sol = load("src2/sol-conditional/results.json")
    ref = controls["parent"]["rows"]
    cohorts = list(cells("rows-cohort"))
    for row, prefix in zip(cohorts, ("", "Csv-", "Cli-", None), strict=True):
        subset = [r for k, r in ref.items() if prefix is None or
                  (k.isdigit() if not prefix else k.startswith(prefix))]
        values = [len(subset)] + [sum(r[key] for r in subset)
                                  for key in ("candidates", "positive", "reference", "scheduled")]
        check(row[0], row[1:], list(map(str, values)))

    runs = [(controls[k], controls[k]["summary"]["seconds"])
            for k in ("parent", "overlap", "retrieval", "group")]
    runs.extend([(qwen, qwen["clock"]["batch_s"]), (sol_group, sol_group["summary"]["elapsed"]),
                 (sol, sol["clock"]["batch_s"])])
    table = [row for row in cells("main_table") if "/59" in row[2]]
    for (run, seconds), row in zip(runs, table, strict=True):
        records = run["rows"]
        check(row[1], records.keys(), ref.keys())
        rates = []
        for case, r in records.items():
            known = ref[case]["reference"]
            check(case, r.get("w", r.get("reference")), known)
            if "scheduled" in r:
                check(case, r["scheduled"], ref[case]["scheduled"])
            if known:
                rates.append(r["hits"] / known)
        check("positive commits", len(rates), 13)
        m = sum(r.get("m", r.get("found")) for r in records.values())
        pairs = sum(r["hits"] for r in records.values())
        check(row[1], row[2:], [f"{m}/59", f"{100*m/59:.2f}", str(pairs),
                                 f"{100*mean(rates):.2f}", f"{seconds:.1f}"])
    arms = load("src2/context-study/results.json")["arms"]
    order = ("full", "none", "random25", "random10", "summary", "relevant")
    for key, row in zip(order, cells("rows-context"), strict=True):
        a = arms[key]["summary"]
        values = [str(a[k]) for k in ("shown", "history_input", "feedback_input", "total_input", "mutants")]
        values += [f"{100*a['mutants']/59:.2f}", str(a["witnesses"]), f"{a['recall']:.2f}",
                   f"{a['feedback_median_s']:.2f}", f"{a['batch_s']:.1f}"]
        check(key, row[1:], values)

    comparison = load("report/final/figures/sol-vs-remt.json")
    filtering = load("report/final/figures/filtering.json")["rows"]
    check("Figure 2", comparison.keys(), ref.keys())
    check("Figure 3", filtering.keys(), ref.keys())
    for case, r in ref.items():
        check(case, comparison[case], dict(known=r["reference"], slots=r["scheduled"],
                                           remt=r["hits"], sol=sol["rows"][case]["hits"]))
        check(case, filtering[case][0], r["positive"])
    check("shared subset", list(map(sum, zip(*filtering.values()))), [59, 49, 52, 48, 15, 37])
    print("Verified Tables 1–3 and the per-commit detection counts in Figures 2–3.")


if __name__ == "__main__":
    main()
