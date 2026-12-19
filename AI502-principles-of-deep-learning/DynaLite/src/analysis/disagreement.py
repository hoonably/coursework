"""Reconstruct Figure 5 from matched command prefixes and intervention replays."""

from pathlib import Path
import json

import numpy as np


def read(path):
    return json.loads(path.read_text())


def extract(root: Path):
    """Compact 600 planner logs and all discordant interventions without storing RGB data."""
    rows = []
    for start in sorted((root / "logs").iterdir()):
        if not start.is_dir():
            continue
        records = {m: read(start / f"{m}.json") for m in ("full", "action", "future", "value")}
        full = records["full"]
        row = {"name": start.name, "fingerprint": full["fingerprint"], "success": {}}
        for mode, log in records.items():
            assert all(
                log[k] == full[k] for k in ("fingerprint", "seed", "reset_attempt", "task", "episode")
            )
            trace = read(root / "traces" / f"{start.name}_{mode}.json")
            assert trace["match"] and trace["length"] == log["steps"]
            row["success"][mode] = log["success"]
            if mode not in ("future", "value"):
                continue
            prefix = []
            for a, b in zip(full["decisions"], log["decisions"]):
                changed = a["executed_actions"] != b["executed_actions"]
                assert changed == (a["winner"] != b["winner"])
                assert a["winner"] == np.argmax(a["values"]) and b["winner"] == np.argmax(b["values"])
                prefix.append([a["winner"], b["values"]])
                if changed:
                    break
            if not changed:
                assert (
                    len(full["decisions"]) == len(log["decisions"]) and log["success"] == full["success"]
                )
            row[mode] = prefix
        if full["success"] != records["value"]["success"]:
            check = read(root / "check" / f"{start.name}.json")
            swap = read(root / "out" / f"{start.name}.json")
            assert (
                check["same_candidates"]
                and check["fingerprint"] == swap["fingerprint"] == full["fingerprint"]
            )
            assert check["decision"] == swap["decision"] == len(row["value"])
            assert all(
                check[m]["score_error"] == check[m]["action_error"] == 0 for m in ("full", "value")
            )
            trace = read(root / "traces" / f"{start.name}_swap.json")
            assert trace["match"] and trace["length"] == swap["steps"]
            row["swap"] = dict(
                decision=swap["decision"],
                success=swap["success"],
                draws={m: check[m]["draws"] for m in ("full", "value")},
            )
            if start.name.startswith("CoffeeSetupMug-"):
                for m in ("value", "swap"):
                    tr = read(root / "traces" / f"{start.name}_{m}.json")
                    row["swap"][m + "_mm"] = tr["pose"][-1][4] * 1000
        rows.append(row)
    assert len(rows) == 150
    return rows


def summarize(rows):
    assert len({x["fingerprint"] for x in rows}) == len(rows) == 150
    first = {"future": [], "value": []}
    margins, flips, cups = [], [], []
    for row in rows:
        for m in first:
            change = 0
            for k, (reference, scores) in enumerate(row[m], 1):
                flip = reference != np.argmax(scores)
                if flip:
                    assert k == len(row[m])
                    change = k
                if m == "value" and max(scores) > 0:
                    a, b = sorted(scores)[-2:]
                    margins.append(b - a)
                    flips.append(flip)
            first[m].append(change)
        if "swap" in row:
            swap = row["swap"]
            assert swap["decision"] == first["value"][-1]
            for draws in swap["draws"].values():
                assert np.shape(draws) == (4, 15) and np.min(draws) > 0.05
            if "value_mm" in swap and row["success"]["full"]:
                cups.append(
                    dict(
                        start=int(row["name"].split("-")[-1]),
                        decision=swap["decision"],
                        value_mm=swap["value_mm"],
                        swap_mm=swap["swap_mm"],
                    )
                )
    bounds = np.quantile(margins, [0, 0.25, 0.5, 0.75, 1])
    q = np.searchsorted(bounds[1:-1], margins, side="left")
    groups = [
        dict(
            quartile=i + 1,
            changes=int(np.sum(np.array(flips)[q == i])),
            n=int(sum(q == i)),
            upper=float(bounds[i + 1]),
        )
        for i in range(4)
    ]
    return dict(first_change=first, margin_groups=groups, mug_pairs=cups)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Staged diagnostics folder after replay")
    args = parser.parse_args()
    print(json.dumps(summarize(extract(args.directory)), indent=2, allow_nan=False))
