"""Controlled test of the observations visible to Compact's Feedback Agent."""

import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from capped import plan
from compact import cpu, first, init, rank
from rounds import (
    OUT,
    REFLECT_TASK,
    ROOT,
    ask,
    context,
    hit,
    observations,
    read,
    schedule,
    study,
    write,
)

BASE = Path(os.environ.get("DELTA_COMPACT_BASE", OUT))
RUN = Path(os.environ.get("DELTA_CONTEXT_DIR", ROOT / ".local/context-20"))
ARMS = ["none", "full", "random25", "random10", "relevant", "summary"]
ORDER = random.Random(20261218).sample(ARMS, len(ARMS))
TASK = REFLECT_TASK + (
    " You see only the supplied subset of observations. When none are "
    "available, reason from the patch and any supplied aggregates. "
    "Do not assume unseen outcomes."
)
WORKERS = 8


def frozen(c):
    x = init(c)
    x["folder"] = src = BASE / c["case"]
    for name in ("live-mutants0", "live-tests0", "live-1"):
        assert (src / (name + ".json")).exists()
    first(x)  # Verify the archived prompt hashes before reusing the first rankings.
    r = read(src / "live-1.json")
    assert schedule(x, x["pairs"]) == r["tests"]
    x["obs"] = observations(x, x["pairs"], r)
    return x


def subset(x, arm):
    p, o = x["pairs"], x["obs"]
    if arm == "full":
        chosen = p
    elif arm == "none":
        chosen = []
    elif arm.startswith("random"):
        # Nested random subsets, with original presentation order restored.
        order = list(p)
        random.Random("context-v1/" + x["c"]["case"]).shuffle(order)
        selected = set(order[: max(1, round(len(p) * int(arm[6:]) / 100))])
        chosen = [k for k in p if k in selected]
    else:
        assert arm in ("relevant", "summary")
        chosen = [k for k in p if hit(o[k])]
    data = context(x, chosen, o)
    if arm == "summary":
        other = [s for s in o.values() if not hit(s)]
        data["omitted_pair_counts_by_output_code"] = dict(
            sorted(Counter(other).items())
        )
    return data, chosen


def decide(x, arm, offline=False, diagnostics=False):
    folder = RUN / arm / x["c"]["case"]
    x = dict(x, folder=folder)
    data, chosen = subset(x, arm)
    if offline:
        assert all(
            (folder / f"{name}.json").exists()
            for name in ("review", "mutants1", "tests1")
        )
    fb = ask(
        folder,
        "review",
        TASK,
        data,
        lambda a: all(isinstance(a.get(k), str) for k in ("mutants", "tests")),
    )
    rev = {k: rank(x, k, fb[k], prefix="") for k in ("mutants", "tests")}
    seq = plan(
        x,
        x["pairs"],
        x["obs"],
        rev,
        0.55,
        2,
        20 if x["plan"]["language"] == "C" else 10,
    )
    assert len(seq) == x["b"] and seq[: len(x["pairs"])] == x["pairs"]
    schedule(x, seq)
    record = {"shown": chosen, "probe": len(x["pairs"]), "pairs": seq}
    if offline:
        prev = read(folder / "schedule.json")
        assert [tuple(t) for t in prev["pairs"]] == seq
        assert [tuple(t) for t in prev["shown"]] == chosen
    else:
        write(folder / "schedule.json", record)
    if diagnostics:
        assert offline
        # Same recorded advice. Restrict only the scheduler, never the API calls.
        for name, obs in [
            ("no_bonus", {}),
            ("shown_only", {k: x["obs"][k] for k in chosen}),
        ]:
            record[name] = plan(
                x,
                x["pairs"],
                obs,
                rev,
                0.55,
                2,
                20 if x["plan"]["language"] == "C" else 10,
            )
    return record


def batch(jobs, fn):
    t = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fn, jobs))
    return time.monotonic() - t


def infer(jobs):
    os.environ["DELTA_LOG_ATTEMPTS"] = "1"
    for arm in ORDER:
        folder = RUN / arm
        if (folder / "api.json").exists():
            continue
        if list(folder.glob("*/*1.json")) or list(folder.glob("*/review.json")):
            raise RuntimeError("Partial run: check receipts before resuming")
        print("API start", arm, time.ctime(), flush=True)
        seconds = batch(jobs, lambda x, arm=arm: decide(x, arm))
        write(folder / "api.json", {"infer2": seconds})
        print("API complete", arm, seconds, flush=True)


def native(jobs):
    for arm in ORDER:
        folder = RUN / arm
        if (folder / "cpu.json").exists():
            continue
        deadline = time.monotonic() + 1500
        while not (folder / "api.json").exists():
            if time.monotonic() > deadline or (RUN / "api.failed").exists():
                raise RuntimeError(f"Missing inference: {arm}")
            time.sleep(1)
        print("Native start", arm, time.ctime(), flush=True)
        with ExitStack() as stack:
            work = []
            for x in jobs:
                row = decide(x, arm, offline=True)
                work.append(
                    dict(
                        x,
                        folder=folder / x["c"]["case"],
                        tmp=Path(stack.enter_context(TemporaryDirectory())),
                        next=row["pairs"][row["probe"] :],
                    )
                )
            t1 = batch(work, lambda x: cpu(x, 1))
            for x in work:
                assert observations(x, x["pairs"], x["one"]) == x["obs"], x["c"]["case"]
            t2 = batch(work, lambda x: cpu(x, 2))
            write(folder / "cpu.json", {"cpu1": t1, "cpu2": t2})
            print("Native complete", arm, t1, t2, flush=True)


if __name__ == "__main__":
    jobs = [frozen(c) for c in study.cases()]
    assert len(jobs) == 20 and sum(x["b"] for x in jobs) == 14038
    print(ORDER, sum(len(x["pairs"]) for x in jobs), flush=True)
    {"infer": infer, "native": native}[sys.argv[1]](jobs)
