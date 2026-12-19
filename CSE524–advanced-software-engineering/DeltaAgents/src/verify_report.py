"""Check the frozen paper against the per-commit exports. Standard library only."""
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results"


def load(path):
    return json.loads((ROOT / path).read_text())


def cells(name):
    tex = (PAPER / (name + ".tex")).read_text()
    for line in tex.splitlines():
        if "&" in line and line.endswith(r"\\"):
            plain = re.sub(r"\\textbf\{([^}]+)\}", r"\1", line[:-2])
            yield [v.strip().replace(",", "") for v in plain.split("&")]


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f"{label}: {actual} != {expected}")


def main():
    controls = load("results/qwen-study/scores.json")
    sol_group = load("results/results.json")["group"]
    qwen = load("results/qwen-conditional/results.json")
    sol = load("results/sol-conditional/results.json")
    ref = controls["parent"]["rows"]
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
    print("Verified all seven rows of the submitted Table 2.")


if __name__ == "__main__":
    main()
