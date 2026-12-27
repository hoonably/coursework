"""Noise-grid choices for the three stages of the sequential RoboCasa planner."""

from itertools import product

STAGES = ("action", "future", "value")
DEPTHS = {"action": (5,), "future": (1, 3, 5), "value": (1, 2, 3, 4, 5) * 3}
NATIVE = {stage: tuple((1 << (1 if n == 2 else n)) - 1 for n in DEPTHS[stage]) for stage in STAGES}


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
