"""Rebuild Figures 5a and 5b from the same paired rollouts used for Table 1."""

import argparse
import numpy as np
from import_panels import panels as panel_documents
from pathlib import Path

from prepare_robocasa import DATA, read, write

MODES = ("full", "future", "value", "future+value")


def first_change(reference, variant):
    """Compare proposal indices only while the executed histories match."""
    a, b = reference["decisions"], variant["decisions"]
    for k, (x, y) in enumerate(zip(a, b), 1):
        changed = x["winner"] != y["winner"]
        assert changed == (x["executed_actions"] != y["executed_actions"])
        if changed:
            return k
    assert len(a) == len(b) and reference["success"] == variant["success"]
    return 0


def build(panels, logs):
    plans = read(panels / "evaluation-plans.json")
    assert all(plans[m]["action"] == plans["full"]["action"] for m in MODES)
    report = read(DATA / "robocasa_evaluation.json")
    rows = {}
    for part in panel_documents(panels):
        assert part["plans"] == plans
        for row in part["rows"]:
            if row["mode"] in MODES:
                key = row["task"], row["episode"], row["mode"]
                assert key not in rows, key
                rows[key] = row
    keys = sorted((t, e) for t, e, m in rows if m == "full")
    assert len(keys) == report["trials"] and len(rows) == len(keys) * len(MODES)
    assert len({rows[t, e, "full"]["fingerprint"] for t, e in keys}) == len(keys)
    changes = {m: [] for m in MODES[1:]}
    horizon = 0
    prefixes = []
    discordant = []
    zeros = zero_flips = 0
    for task, episode in keys:
        runs = {}
        for mode in MODES:
            row = rows[task, episode, mode]
            rel = Path(f"{task}-{episode:02d}") / f"{mode}.json"
            paths = [root / rel for root in logs if (root / rel).is_file()]
            assert len(paths) == 1, (rel, paths)
            run = read(paths[0])
            for field in ("fingerprint", "seed", "reset_attempt"):
                assert run[field] == row[field] == rows[task, episode, "full"][field]
            for field in ("task", "episode", "mode", "success", "latency"):
                assert run[field] == row[field], (rel, field)
            decisions = run["decisions"]
            assert len(decisions) == len(row["latency"])
            assert decisions[0]["winner"] == row["first_winner"]
            assert all(d["calls"] == report["modes"][mode]["calls"] for d in decisions)
            horizon = max(horizon, len(decisions))
            runs[mode] = run
        for mode in changes:
            changes[mode].append(first_change(runs["full"], runs[mode]))
        k = changes["value"][-1]
        ref, variant = runs["full"], runs["value"]
        for j, d in enumerate(variant["decisions"][:k or None], 1):
            scores = sorted(d["values"])
            assert scores[-1] == d["values"][d["winner"]]
            if scores[-1] > 0:
                prefixes.append((task, scores[-1] - scores[-2], j == k))
            else:
                zeros += 1
                zero_flips += int(j == k)
        if ref["success"] != variant["success"]:
            discordant.append((task, episode, k, int(variant["success"])))
    print("discordant", discordant)
    print("zeros", zeros, zero_flips)
    detail = {}
    for name in ["pooled", *report["tasks"]]:
        part = [r for r in prefixes if name == "pooled" or r[0] == name]
        margins = np.array([r[1] for r in part])
        flips = np.array([r[2] for r in part])
        cuts = np.quantile(margins, [.25, .5, .75])
        bins = np.searchsorted(cuts, margins, side="left")
        detail[name] = dict(n=np.bincount(bins, minlength=4).tolist(),
                            flips=[int(flips[bins == i].sum()) for i in range(4)],
                            cuts=cuts.tolist())
        print(name, detail[name])
        if name == "pooled":
            groups = [dict(quartile=i+1, n=detail[name]["n"][i],
                           changes=detail[name]["flips"][i], upper=float(upper))
                      for i, upper in enumerate([*cuts, max(margins)])]
    assert sum(detail["pooled"]["flips"]) + zero_flips == sum(k > 0 for k in changes["value"])
    for mode, indices in changes.items():
        assert len(keys) - indices.count(1) == report["modes"][mode]["same_first_winner"]
        print(mode, "first / by ten / ever:", [sum(0 < k <= i for k in indices)
                                               for i in (1, 10, horizon)])
    path = DATA / "first_divergence.json"
    data = read(path)
    data.update(first_change=changes, horizon=horizon, margin_groups=groups,
                margin_audit=detail, zero_scores=zeros, zero_flips=zero_flips)
    assert sorted(p["start"] for p in data["mug_pairs"]) == sorted(
        e for t, e, k, won in discordant if t == "CoffeeSetupMug" and not won)
    write(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", type=Path, help="Directory used by import_panels.py")
    parser.add_argument("logs", nargs="+", type=Path, help="Rollout roots containing Task-00/mode.json")
    args = parser.parse_args()
    build(args.panels, args.logs)
