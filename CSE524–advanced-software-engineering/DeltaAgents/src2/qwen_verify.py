"""Reconstruct all decisions offline, requiring complete cached Qwen responses."""

import json
from unittest.mock import patch

import baselines
import qwen_agents as q
from qwen_score import main as score
from rounds import read, schedule


def verify_decisions():
    assert len(list((baselines.DEST / "answers").glob("*.json"))) == 153
    assert all(
        (baselines.DEST / (name + "-clock.json")).exists() for name in baselines.FIXED
    )
    assert (q.RUN / "clock.json").exists()
    xs = q.prepare()
    for x in xs:
        x["decisions"] = {}

    def check_record(path, data):
        old = read(path)

        assert json.loads(json.dumps(data)) == old, path

    with (
        patch(
            "urllib.request.urlopen", side_effect=RuntimeError("missing saved response")
        ),
        patch.object(q, "write", check_record),
    ):
        q.select(xs)
        q.filter_tests(xs, 1)
        for x in xs:
            x["one"] = read(x["folder"] / "live-1.json")
            assert schedule(x, x["pairs"]) == x["one"]["tests"]
            q.feedback(x)
        q.filter_tests(xs, 2)
        for x in xs:
            assert schedule(x, x["next"]) == read(x["folder"] / "live-2.json")["tests"]
            c = x["c"]
            packets = {c["post"]: baselines.mc.inputs(c)}
            for name in baselines.FIXED:
                expected = baselines.fixed(c, name, packets)
                actual = read(baselines.DEST / c["case"] / (name + ".json"))
                assert actual["tests"] == expected, (name, c["case"])
    print("Verified all schedules without model access.")


if __name__ == "__main__":
    verify_decisions()
    score()
