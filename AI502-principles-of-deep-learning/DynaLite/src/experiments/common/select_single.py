"""Reduce cached pre-ensemble outputs into per-budget CliffStop frontiers."""

import os
import subprocess
from itertools import product

import numpy as np
from design import NATIVE, charge, choices, plans

RANK_SLACK = 2e-6


def winners(scores):
    active = scores > np.float32(0.05)
    count = active.sum(axis=-1)
    means = (scores.astype(np.float64) * active).sum(axis=-1) / np.maximum(count, 1)
    ensemble = np.where(count >= 8, means, 0.0)
    return ensemble, ensemble.argmax(axis=-1)


def bounds(scores, gaps, tau):
    ensemble, winner = winners(scores)
    high = ensemble.max(axis=-1, keepdims=True)
    possible = (ensemble > 0) & (high - ensemble <= RANK_SLACK)
    possible[np.arange(len(winner)), winner] = True
    exceeds = gaps > tau[:, None]
    return (
        int(np.all(exceeds | ~possible, axis=1).sum()),
        int(np.any(exceeds & possible, axis=1).sum()),
        float(np.where(possible, gaps, np.inf).min(axis=1).sum()),
        float(np.where(possible, gaps, -np.inf).max(axis=1).sum()),
    )


def cached(row, stage, schedule):
    if stage == "future":
        return [
            [w["future_scores"][str(i)][str(schedule[i // 5])] for i in range(15)]
            for w in row["workers"]
        ]
    return [[w["value_scores"][str(i)][str(schedule[i])] for i in range(15)] for w in row["workers"]]


def future_frontier(rows, gaps, tau):
    best = {}
    lower = {}
    for plan in plans("future"):
        n = sum(map(charge, plan))
        scores = np.asarray([cached(r, "future", plan) for r in rows], dtype=np.float32)
        lo, hi, a, b = bounds(scores, gaps, tau)
        best[n] = min(best.get(n, (21, float("inf"), ())), (hi, b, plan))
        lower[n] = min(lower.get(n, (21, float("inf"))), (lo, a))
    return [
        dict(calls=n, lower=lower[n][0], upper=item[0], gap=item[1], mask=item[2])
        for n, item in sorted(best.items())
    ]


def value_frontier(rows, gaps, tau, out, program):
    patterns = list(product(*(choices(x) for x in NATIVE["value"][:5])))
    assert len(patterns) == 512
    cost = np.array([sum(map(charge, p)) for p in patterns], dtype="<i4")
    sums = np.zeros((3, len(rows), 4, 512), dtype="<f8")
    counts = np.zeros(sums.shape, dtype="u1")
    for branch in range(3):
        for s, r in enumerate(rows):
            for lane, w in enumerate(r["workers"]):
                v = np.asarray(
                    [
                        [w["value_scores"][str(branch * 5 + i)][str(mask)] for i, mask in enumerate(p)]
                        for p in patterns
                    ],
                    dtype=np.float32,
                )
                active = v > np.float32(0.05)
                counts[branch, s, lane] = active.sum(axis=1)
                sums[branch, s, lane] = (v * active).sum(axis=1, dtype=np.float64)
    inputs = out / "value_search.bin"
    with inputs.open("wb") as fh:
        for array in (
            sums,
            counts,
            cost,
            np.asarray(gaps, dtype="<f8"),
            np.asarray(gaps > tau[:, None], dtype="u1"),
        ):
            fh.write(array.tobytes())
    res = subprocess.run(
        [str(program), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": os.environ.get("PAPER_SEARCH_THREADS", "12")},
    )
    frontier = []
    for line in res.stdout.splitlines():
        n, lo, hi, low_distance, high_distance, a, b, c = line.split()
        mask = patterns[int(a)] + patterns[int(b)] + patterns[int(c)]
        frontier.append(
            dict(calls=int(n), lower=int(lo), upper=int(hi), gap=float(high_distance), mask=mask)
        )
    if [r["calls"] for r in frontier] != list(range(15, 43)):
        raise ValueError("Incomplete Value-only budget coverage")
    return frontier


def choose(frontier, *, reject_ambiguous=False):
    """Use conservative bounds. Require a stop that holds under the rounding bounds."""
    for now, next_ in zip(frontier, frontier[1:]):
        if next_["calls"] != now["calls"] + 1:
            raise ValueError("Missing one-call look-ahead")
        if now["upper"] <= 2 and now["upper"] - next_["lower"] <= 1:
            return dict(qualified=True, **now)
        if reject_ambiguous and now["lower"] <= 2 and now["lower"] - next_["upper"] <= 1:
            raise ValueError(
                f"Native score ties need resolution at {now['calls']} calls: {now}, {next_}"
            )
    return dict(qualified=False, **frontier[-1])


def search(rows, dest, program, *, reject_ambiguous=False):
    if len(rows) != 20 or len({row["index"] for row in rows}) != 20:
        raise ValueError("Expected twenty disjoint calibration scenes")
    gaps = np.asarray([row["gaps_mm"] for row in rows])
    tau = np.asarray([row["tau_mm"] for row in rows])
    for stage in ("future", "value"):
        scores = np.asarray([cached(row, stage, NATIVE[stage]) for row in rows], dtype=np.float32)
        ensemble, winner = winners(scores)
        if not np.allclose(ensemble, [row["official_scores"] for row in rows], rtol=0, atol=1e-6):
            raise ValueError(f"Official score did not reconstruct from {stage} cache")
        if list(winner) != [r["official_winner"] for r in rows]:
            raise ValueError(f"Official winner did not reconstruct from {stage} cache")
    frontiers = {
        "future": future_frontier(rows, gaps, tau),
        "value": value_frontier(rows, gaps, tau, dest, program),
    }
    selected = {
        name: choose(frontier, reject_ambiguous=reject_ambiguous) for name, frontier in frontiers.items()
    }
    return frontiers, selected
