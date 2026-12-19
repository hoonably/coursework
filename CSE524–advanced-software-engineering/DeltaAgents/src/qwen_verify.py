"""Verify the saved Table 2 control schedules and score their observations."""

import baselines
from qwen_score import main as score
from rounds import read, study


def verify_decisions():
    assert len(list((baselines.DEST / "answers").glob("*.json"))) == 153
    for case in study.cases():
        packets = {case["post"]: baselines.mc.inputs(case)}
        for name in baselines.FIXED:
            expected = baselines.fixed(case, name, packets)
            observed = read(baselines.DEST / case["case"] / (name + ".json"))
            assert observed["tests"] == expected, (name, case["case"])
    print("Verified the three model-free schedules and Qwen group scoring")


if __name__ == "__main__":
    verify_decisions()
    score()
