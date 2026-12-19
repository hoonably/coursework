"""Selective feedback from the recorded first-round outcomes."""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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

RUN = Path(os.environ.get("DELTA_CONTEXT_DIR", ROOT / ".local/context-20"))
TASK = REFLECT_TASK + (
    " You see only the supplied subset of observations. When none are "
    "available, reason from the patch and any supplied aggregates. "
    "Do not assume unseen outcomes."
)
WORKERS = 8


def decide(x, offline=False):
    folder = RUN / "relevant" / x["c"]["case"]
    x = dict(x, folder=folder)
    chosen = [pair for pair in x["pairs"] if hit(x["obs"][pair])]
    data = context(x, chosen, x["obs"])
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
    return record


def batch(jobs, fn):
    t = time.monotonic()
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(fn, jobs))
    return time.monotonic() - t
