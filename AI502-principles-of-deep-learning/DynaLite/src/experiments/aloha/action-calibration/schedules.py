"""Action-generator schedules. The first denoiser call is at the released starting noise."""

from itertools import combinations
from math import comb

STAGES = ("action", "future", "value")
OFFICIAL = dict(action=(10,), future=(1, 3, 5), value=(1, 2, 3, 4, 5) * 3)
REDRAWS = {
    f"redraw_{i + 1}": base
    for i, base in enumerate((410003, 520019, 630043, 740057, 850061, 960077, 1070081, 1180097))
}
GRIDS = {}
BY_BUDGET = {}
for count in range(1, 11):
    names = []
    for rest in combinations(range(1, 10), count - 1):
        grid = (0, *rest)
        name = "grid_" + "".join(map(str, grid))
        GRIDS[name] = grid
        names.append(name)
    BY_BUDGET[count] = tuple(names)
    assert len(names) == comb(9, count - 1)
MODES = ("official", *GRIDS, *(f"even_{n}" for n in range(1, 11)), *REDRAWS, "fine50")
INDEX = {s: i for i, s in enumerate(MODES)}
assert len(GRIDS) == 512 and len(MODES) == len(INDEX)


def depth(name):
    if name in GRIDS:
        return len(GRIDS[name])
    if name.startswith("even_"):
        return int(name[5:])
    return 50 if name == "fine50" else 10


def steps(name, stage):
    return (depth(name),) if stage == "action" else OFFICIAL[stage]


def stage_calls(name):
    return dict(action=depth(name), future=9, value=42)


def explicit_grid(name, stage, draw):
    if stage != "action":
        return ()
    # First-only uses the vendor's one-call direct clean prediction. For N >= 2
    # every subset, including ones ending early, indexes the SAME 10-call grid.
    if name in GRIDS and depth(name) > 1:
        return GRIDS[name]
    # Native "2 steps" invokes one network call; use both endpoint calls instead.
    return (0, 9) if name == "even_2" else ()


def budget(name):
    return 4 * sum(stage_calls(name).values())
