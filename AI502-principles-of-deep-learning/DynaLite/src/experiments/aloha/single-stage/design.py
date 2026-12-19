"""Noise-grid choices for the three single-stage ALOHA experiments."""

import json
from itertools import product
from pathlib import Path

STAGES = ("action", "future", "value")
DEPTHS = {"action": (10,), "future": (1, 3, 5), "value": (1, 2, 3, 4, 5) * 3}
NATIVE = {stage: tuple((1 << (1 if n == 2 else n)) - 1 for n in DEPTHS[stage]) for stage in STAGES}


def action_schedule():
    """Reuse the action grid calibrated before the single-stage scoring study."""
    action_root = Path(__file__).resolve().parent.parent / "aloha-action"
    replayed = action_root / "output/selection.json"
    selection = replayed if replayed.is_file() else action_root / "selection.json"
    grid = json.loads(selection.read_text())["selected"]
    if grid == "official":
        return NATIVE["action"]
    if not grid.startswith("grid_") or not grid[5:].isdigit():
        raise ValueError(f"Unsupported selected action grid: {grid}")
    return (sum(1 << int(position) for position in grid[5:]),)


ACTION = {**NATIVE, "action": action_schedule()}


def choices(full):
    return tuple(range(1, full + 1, 2))


def charge(mask):
    return mask.bit_count()


def positions(mask):
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


def plans(stage):
    return product(*(choices(full) for full in NATIVE[stage]))


def total(plan):
    return 4 * sum(charge(m) for stage in STAGES for m in plan[stage])


def validate(plan):
    if set(plan) != set(STAGES):
        raise ValueError("Missing stage")
    for stage in STAGES:
        if len(plan[stage]) != len(NATIVE[stage]):
            raise ValueError(f"Changed the {stage} ensemble size")
        for mask, full in zip(plan[stage], NATIVE[stage], strict=True):
            if mask < 1 or mask > full or mask % 2 != 1:
                raise ValueError(f"Invalid {stage} schedule: {mask}")


def uniform_control(stage, selected):
    """Match the total NFE with a common per-draw cap and uniform positions."""
    widths = tuple(charge(full) for full in NATIVE[stage])
    budget = sum(charge(mask) for mask in selected)
    depth = [1] * len(widths)
    for limit in range(2, max(widths) + 1):
        for draw, width in enumerate(widths):
            if sum(depth) < budget and width >= limit:
                depth[draw] += 1
    masks = []
    for kept, width in zip(depth, widths, strict=True):
        grid = (0,) if kept == 1 else tuple(round(i * (width - 1) / (kept - 1)) for i in range(kept))
        masks.append(sum(1 << i for i in grid))
    return {**NATIVE, stage: tuple(masks)}
