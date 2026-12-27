"""RoboCasa Action proposal tolerance and Future/Value winner tolerance."""

from statistics import mean
from design import NATIVE, charge, choices
from select_single import search


def calibrate(rows, root):
    if len(rows) != 20 or {r["index"] for r in rows} != set(range(20)):
        raise ValueError("Expected twenty calibration scenes")
    binary = root / "search_value"
    chosen_action = []
    for nfe in range(1, 6):
        choices_ = []
        for mask in choices(NATIVE["action"][0]):
            if charge(mask) != nfe:
                continue
            gaps = [g for row in rows for g in row["action_gaps"][str(mask)]]
            tau = [g for row in rows for g in row["action_tau"]]
            choices_.append((sum(g > t for g, t in zip(gaps, tau)), mean(gaps), mask))
        count, gap, mask = min(choices_)
        chosen_action.append(dict(calls=nfe, exceeds=count, mean_mm=gap, mask=(mask,)))
    action = next(
        (
            now
            for now, after in zip(chosen_action, chosen_action[1:])
            if now["exceeds"] <= 8 and now["exceeds"] - after["exceeds"] <= 4
        ),
        chosen_action[-1],
    )

    frontiers, selected = search(rows, root, binary)
    chosen = {
        "action": action["mask"],
        **{stage: selected[stage]["mask"] for stage in ("future", "value")},
    }
    return dict(
        single_stages=chosen,
        selected={"action": action, **selected},
        frontiers={"action": chosen_action, **frontiers},
    )
