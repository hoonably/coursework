"""Recompute the RoboCasa results from matched rollout measurements."""

import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "report/final/figure/data"
PANEL = ROOT / "results/paper/robocasa/rollouts.json.gz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_panel(path, tasks, modes):
    """Check the complete grid and initial conditions before computing any deltas."""
    panel = {mode: {} for mode in modes}
    expected = {(task, i) for task in tasks for i in range(50)}
    with gzip.open(path, "rt") as stream:
        for row in json.load(stream):
            key = row["task"], row["episode"]
            group = panel[row["mode"]]
            require(key not in group, f"Duplicate {key} in {row['mode']}")
            require(row["latency"] and all(math.isfinite(t) and t > 0 for t in row["latency"]),
                    f"Invalid latency at {key}")
            group[key] = row
    ref = panel["full"]
    for name, group in panel.items():
        require(group.keys() == expected, f"Incomplete or unexpected starts in {name}")
        for key, row in group.items():
            for field in ("fingerprint", "seed", "reset_attempt"):
                require(row[field] == ref[key][field], f"{name} {key}: mismatched {field}")
    require(len({r["fingerprint"] for r in ref.values()}) == len(expected), "Repeated start")
    return panel


def decision_time(group):
    return median(t for row in group.values() for t in row["latency"])


def verify():
    report = json.loads((DATA / "robocasa_evaluation.json").read_text())
    plans = json.loads((DATA / "robocasa_joint_plans.json").read_text())
    require(len(report["tasks"]) == 10 and len(plans) == 8, "Unexpected study size")
    panel = load_panel(PANEL, report["tasks"], plans)
    ref = panel["full"]
    baseline = decision_time(ref)
    lines = ["| Schedule | A / F / V | Calls | Median (s) | Speedup | Same winner | Gap (mm) | Success |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for name, group in panel.items():
        stages = [4 * sum(mask.bit_count() for mask in plans[name][stage])
                  for stage in ("action", "future", "value")]
        seconds = decision_time(group)
        delta = [r["success"] - ref[k]["success"] for k, r in group.items()]
        metrics = dict(stages=stages, calls=sum(stages), p50_seconds=seconds,
                       speedup=baseline / seconds, mean_gap_mm=mean(r["gap_mm"] for r in group.values()),
                       successes=sum(r["success"] for r in group.values()),
                       same_first_winner=sum(r["first_winner"] == ref[k]["first_winner"]
                                             for k, r in group.items()),
                       gain=delta.count(1), loss=delta.count(-1))
        recorded = report["modes"][name]
        for field, val in metrics.items():
            ok = math.isclose(val, recorded[field], abs_tol=1e-10) if isinstance(val, float) else val == recorded[field]
            require(ok, f"{name}: {field} differs from report")
        for task in report["tasks"]:
            count = sum(group[task, i]["success"] for i in range(50))
            require(count == recorded["by_task"][task]["successes"], f"{name}: {task}")
        label = name.title().replace("+", " + ")
        calls = " / ".join(map(str, stages))
        lines.append(f"| {label} | {calls} | {sum(stages)} | {seconds:.2f} | {baseline/seconds:.2f}× "
                     f"| {metrics['same_first_winner']}/500 | {metrics['mean_gap_mm']:.2f} "
                     f"| {metrics['successes']/5:.1f}% |")
    joint, pair = panel["action+future+value"], panel["future+value"]
    flips = sum(joint[k]["success"] != pair[k]["success"] for k in ref)
    require(flips == 34, "Unexpected disagreement between 96-call schedules")
    return "\n".join(lines)


if __name__ == "__main__":
    print(verify())
