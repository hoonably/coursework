"""Matched reductions in the four-candidate Cosmos ALOHA planner."""

STAGES = ("action", "future", "value")
FUTURE = (1, 3, 5)
VALUE = (1, 2, 3, 4, 5)
OFFICIAL = {"action": (10,), "future": FUTURE, "value": VALUE * 3}
REDRAWS = {"redraw_1": 410003, "redraw_2": 520019, "redraw_3": 630043, "redraw_4": 740057}
CONTROLS = (*REDRAWS, "fine")
PLANS = {"official": dict(OFFICIAL, group="official", early=False)}
for name in REDRAWS:
    PLANS[name] = dict(OFFICIAL, group="control", early=False)
PLANS["fine"] = dict(
    action=OFFICIAL["action"],
    future=(3, 5, 9),
    value=(3, 3, 5, 7, 9) * 3,
    group="control",
    early=False,
)
MODES = tuple(PLANS)


def steps(mode, stage):
    return PLANS[mode][stage]


def explicit_grid(mode, stage, draw):
    depth = steps(mode, stage)[draw]
    if PLANS[mode]["early"] and 3 <= depth < OFFICIAL[stage][draw]:
        return tuple(round(i * 8 / (depth - 1)) for i in range(depth))
    return ()


def stage_calls(mode):
    # The pinned 2AB sampler uses one network evaluation at nominal two steps.
    return {stage: sum(1 if n == 2 else n for n in steps(mode, stage)) for stage in STAGES}


def budget(mode):
    return 4 * sum(stage_calls(mode).values())
