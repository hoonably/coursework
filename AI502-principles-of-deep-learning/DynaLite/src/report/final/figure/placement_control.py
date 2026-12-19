"""Compare RoboCasa joint grids with every placement at identical per-draw depths."""

import argparse
import json
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[4] / "results/figure-data"
STAGES = ("action", "future", "value")


def placements(full, selected):
    choices = []
    even = []
    for native, mask in zip(full, selected, strict=True):
        n = mask.bit_count()
        choices.append([m for m in range(1, native + 1, 2) if m.bit_count() == n])
        indices = np.linspace(0, native.bit_length() - 1, n)
        even.append(sum(1 << int(round(i)) for i in indices))
    return list(product(*choices)), tuple(even)


@lru_cache(maxsize=160)
def load_case(cache, index, mask):
    row = json.loads((cache / str(index) / f"{mask}.json").read_text())
    assert row["index"] == index and row["mask"] == mask and len(row["scores"]) == 4
    return row


def score(cache, action, future, value):
    gaps = []
    for i in range(20):
        row = load_case(cache, i, action[0])
        raw = np.array([
            [worker[str(j)][str(future[j // 5])][str(mask)] for j, mask in enumerate(value)]
            for worker in row["scores"]
        ], dtype=np.float32)
        assert raw.shape == (4, 15) and np.isfinite(raw).all()
        votes = raw > np.float32(0.05)
        count = votes.sum(axis=1)
        means = (raw * votes).sum(axis=1, dtype=np.float64) / count.clip(1)
        scores = np.where(count >= 8, means, 0)
        plausible = (scores.max() - scores <= 2e-6) & (scores > 0)
        plausible[scores.argmax()] = True
        worst = float(np.max(np.array(row["gaps_mm"])[plausible]))
        gaps.append((worst > row["tau_mm"], worst))
    return sum(x for x, _ in gaps), float(np.mean([d for _, d in gaps]))


def audit(cache):
    plans = json.loads((DATA / "robocasa_joint_plans.json").read_text())
    results = {}
    for name, plan in plans.items():
        if "+" not in name:
            continue
        options, uniform = zip(*(placements(plans["full"][s], plan[s]) for s in STAGES))
        scores = {p: score(cache, *p) for p in product(*options)}
        selected = tuple(tuple(plan[s]) for s in STAGES)
        assert scores[selected] == min(scores.values())
        results[name] = dict(
            placements=len(scores), within_limit=sum(n <= 2 for n, _ in scores.values()),
            selected_above=scores[selected][0], uniform_above=scores[uniform][0],
            selected_gap_mm=scores[selected][1], uniform_gap_mm=scores[uniform][1],
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Merged joint cache containing scene folders 0 to 19")
    result = audit(parser.parse_args().cache)
    (DATA / "placement_control.json").write_text(json.dumps(result, indent=2) + "\n")
