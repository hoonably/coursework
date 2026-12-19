"""Measure Broad with the same eight workers and shared project setup as Compact."""

import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import rounds
from compact import cpu

ROOT = rounds.OUT / "matched-broad"


def second(x):
    obs = rounds.observations(x, x["pairs"], x["one"])
    rounds.revisit(x, x["pairs"], obs, "broad-")
    revised = rounds.read(x["folder"] / "broad-revised.json")
    # Hold the interpolation weight fixed when masking either signal.
    arms = {
        name: rounds.finish(x, x["pairs"], o, ranks)
        for name, o, ranks in [
            ("static", {}, x["prior"]),
            ("advice", {}, revised),
            ("evidence", obs, x["prior"]),
            ("full", obs, revised),
        ]
    }
    rounds.write(x["folder"] / "arms.json", arms)
    x["next"] = arms["full"][len(x["pairs"]) :]


def run(stage="all"):
    rounds.OUT = ROOT
    cases = rounds.study.cases()
    path = ROOT / "clock.json"

    def phase(label, f, items):
        tick = time.monotonic()
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(f, items))
        clock[label] = time.monotonic() - tick
        rounds.write(path, clock)
        print(clock, flush=True)

    if stage != "finish":
        if list(ROOT.glob("*/*.json")):
            raise RuntimeError("Use an empty directory to time Broad")
        clock = {}
        phase("infer1", rounds.grade_all, cases)
        if stage == "rank":
            return
    else:
        clock = rounds.read(path)
        assert set(clock) == {"infer1"}
    jobs = [rounds.prepare(c) for c in cases]
    with ExitStack() as stack:
        for x in jobs:
            x["tmp"] = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            x["pairs"] = rounds.probe(x)
        phase("cpu1", lambda x: cpu(x, 1, "native"), jobs)
        phase("infer2", second, jobs)
        phase("cpu2", lambda x: cpu(x, 2, "native"), jobs)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "all")
