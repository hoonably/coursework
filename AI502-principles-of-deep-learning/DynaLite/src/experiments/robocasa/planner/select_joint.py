"""Enumerate all 16 x 64 x 512^3 schedules, sharing each conditional value scan."""

import subprocess
import os
from itertools import product

import numpy as np
from design import NATIVE, charge, choices
from joint_data import GROUPS, OUT, ROOT, action_bank
from protocol import load as read
from protocol import save as write


def branch_tables(rows, branch, fm, patterns):
    sums, counts = [], []
    for row in rows:
        lane_sum, lane_count = [], []
        for worker in row["scores"]:
            vals = np.stack(
                [
                    np.array(
                        [worker[str(branch * 5 + k)][str(fm)][str(v)] for v in choices(full)],
                        dtype=np.float32,
                    )[patterns[:, k] // 2]
                    for k, full in enumerate(NATIVE["value"][:5])
                ],
                axis=-1,
            )
            active = vals > np.float32(0.05)
            lane_sum.append((vals * active).sum(axis=1, dtype=np.float64))
            lane_count.append(active.sum(axis=1))
        sums.append(lane_sum)
        counts.append(lane_count)
    return np.asarray(sums, "<f8"), np.asarray(counts, "u1")


def scan(binary, path, table, future, costs, gaps, exceed):
    with path.open("wb") as stream:
        for field in (0, 1):
            for branch, fm in enumerate(future):
                table[branch, fm][field].tofile(stream)
        for data in (costs, gaps, exceed):
            data.tofile(stream)
    output = subprocess.check_output(
        [str(binary), str(path)],
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": os.environ.get("PAPER_SEARCH_THREADS", "32")},
    )
    results = []
    for line in output.splitlines():
        n, lo, hi, lo_gap, hi_gap, *which = line.split()
        results.append(
            [int(n), int(lo), int(hi), float(lo_gap), float(hi_gap), *[int(v) for v in which]]
        )
    if [r[0] for r in results] != list(range(15, 43)):
        raise ValueError("Value budgets missing")
    return results


def main():
    cache = OUT / "cache"
    bank = action_bank()
    scenes = sorted(int(p.name) for p in cache.iterdir() if p.is_dir())
    if scenes != list(range(20)):
        raise ValueError(f"Expected twenty unique scenes: {scenes}")
    patterns = np.array(list(product(*(choices(v) for v in NATIVE["value"][:5]))))
    costs = np.asarray([sum(map(charge, map(int, pat))) for pat in patterns], "<i4")
    assert patterns.shape == (512, 5)
    f_grids = list(product(*(choices(v) for v in NATIVE["future"])))
    front = {g: {} for g in GROUPS}
    lower = {g: {} for g in GROUPS}
    for mask in bank:
        rows = [read(cache / str(i) / f"{mask}.json") for i in scenes]
        if any(
            r["index"] != s or r["mask"] != mask or len(r["scores"]) != 4 for s, r in zip(scenes, rows)
        ):
            raise ValueError("Calibration keys do not match")
        gaps = np.asarray([r["gaps_mm"] for r in rows], "<f8")
        exceed = np.asarray(gaps > np.array([r["tau_mm"] for r in rows])[:, None], "u1")
        table = {
            (b, m): branch_tables(rows, b, m, patterns)
            for b, full in enumerate(NATIVE["future"])
            for m in choices(full)
        }
        for f in f_grids:
            dest = OUT / "scans" / str(mask) / ("-".join(map(str, f)) + ".json")
            if not dest.exists():
                write(
                    dest,
                    scan(ROOT / "search_value", OUT / "cpu-input.bin", table, f, costs, gaps, exceed),
                )
            for n, lo, hi, lo_gap, hi_gap, a, b, c in read(dest):
                v = patterns[[a, b, c]].reshape(-1).tolist()
                budget = 4 * (charge(mask) + sum(map(charge, f)) + n)
                plan = dict(action=[mask], future=list(f), value=v)
                for g in GROUPS:
                    if (
                        ("action" not in g and mask != NATIVE["action"][0])
                        or ("future" not in g and f != NATIVE["future"])
                        or ("value" not in g and n != 42)
                    ):
                        continue
                    # If value is fixed, 42 calls has exactly one possible full mask.
                    score = (hi, hi_gap, mask, f, a, b, c)
                    old = front[g].get(budget)
                    if old is None or score < old[0]:
                        front[g][budget] = (score, plan)
                    lower[g][budget] = min(lower[g].get(budget, 21), lo)
        print("searched action mask", mask, flush=True)
    selected = {}
    for g, field in front.items():
        frontier = {
            n: dict(
                calls=n, above=entry[0][0], lower=lower[g][n], gap_mm=entry[0][1] / 20, plan=entry[1]
            )
            for n, entry in sorted(field.items())
        }
        qual = next(
            (
                p
                for n, p in frontier.items()
                if n + 4 in frontier and p["above"] <= 2 and p["above"] - frontier[n + 4]["lower"] <= 1
            ),
            None,
        )
        selected[g] = dict(
            selected=qual or frontier[max(frontier)], qualified=bool(qual), frontier=frontier
        )
    counts = {
        g: (16 if "action" in g else 1) * (64 if "future" in g else 1) * (512**3 if "value" in g else 1)
        for g in GROUPS
    }
    write(
        OUT / "selection.json",
        dict(groups=selected, calibration_indices=scenes, schedule_counts=counts, action_bank=bank),
    )


if __name__ == "__main__":
    main()
