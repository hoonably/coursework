"""Native controls for the joint mutant/test study. Scoring lives in tables.py."""

import math
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capped import plan, start

# rounds initializes the shared study module paths.
# isort: split
import group_baseline as groups
import matched_controls as mc
from baseline_policy import lexical_policy
from compact import cpu, init
from rounds import (
    OUT,
    ask,
    execute,
    finish,
    observations,
    probe,
    read,
    study,
    with_prior,
    write,
)
from selection import history_vectors

DEST = OUT / "comparators"
FIXED = ("parent", "overlap", "retrieval", "group")
ARMS = (*FIXED, "adaptive", "wide")


def fixed(c, name, packets=None):
    p = Path(c["path"])
    src = read(p / "plan.json")
    pre = read(p / "initial/pre.json")
    tests = sorted(t for t, v in pre["original"].items() if v is not None)
    vectors = history_vectors(pre)
    sel = [
        m["id"]
        for m in sorted(
            src["candidates"],
            key=lambda m: (-len(vectors[m["id"]]["killed"]), m["distance"], m["id"]),
        )[:20]
    ]
    repo = study.repo_for(c)
    if name == "parent":
        return {
            i: sorted(
                tests,
                key=lambda t: (
                    t not in vectors[i]["killed"],
                    t not in vectors[i]["reached"],
                    study.key("filter/" + t),
                ),
            )[: math.ceil(len(tests) / 4)]
            for i in sel
        }
    if name == "overlap":
        return lexical_policy(src, repo, tests, sel)
    if name == "retrieval":
        return mc.retrieval(src, repo, tests, sel)
    _, _, ids, buckets, jobs, mapping = packets[c["post"]]
    assert sel == ids
    answers = [
        read(DEST / "answers" / f"{c['post']}-{i}.json") for i in range(len(jobs))
    ]
    return groups.group_order(buckets, sel, answers, mapping)


def query(job):
    key, (packet, schema) = job
    return ask(
        DEST / "answers",
        key,
        groups.FILTER,
        packet,
        lambda a: groups.validate(schema, a) is None,
        schema,
    )


def adaptive(c, name):
    """Same build caps and count updates as Compact. Use only retrieval and parent records."""
    x = init(c)
    x["folder"] = DEST / c["case"]
    cheap = x["plan"]["language"] == "C"
    tick = time.monotonic()
    ranked = mc.retrieval(
        x["plan"], x["repo"], sorted(x["ts"]), [m["id"] for m in x["rows"]]
    )
    # Use a common test prior, taking the best rank over changed files.
    scores = {t: 1 for t in x["ts"]}
    for tests in ranked.values():
        for j, t in enumerate(tests):
            scores[t] = max(scores[t], 9 - 5 * j / len(tests))
    x["prior"] = {
        "mutants": [5] * len(x["rows"]),
        "tests": [scores[t] for t in x["ts"]],
    }
    if name == "wide":
        with_prior(x, x["prior"])
        x["pairs"] = probe(x)
    else:
        x["pairs"] = start(x, 0.18, 0.75 if cheap else 0.35, 50 if cheap else 10)
    elapsed = time.monotonic() - tick
    with tempfile.TemporaryDirectory() as tmp:
        x["tmp"] = Path(tmp)
        cpu(x, 1, name)
        tick = time.monotonic()
        obs = observations(x, x["pairs"], x["one"])
        if name == "wide":
            pairs = finish(x, x["pairs"], obs, x["prior"])
        else:
            pairs = plan(x, x["pairs"], obs, x["prior"], 0.55, 2, 20 if cheap else 10)
        x["next"] = pairs[len(x["pairs"]) :]
        elapsed += time.monotonic() - tick
        cpu(x, 2, name)
    return elapsed


def run(name):
    cases = study.cases()
    if list(DEST.glob(f"*/{name}*.json")) or (
        name == "group" and list((DEST / "answers").glob("*.json"))
    ):
        raise RuntimeError("Require a fresh output location for " + name)
    with ThreadPoolExecutor(8) as pool:
        packets = None
        clock = dict(infer=0.0)
        if name == "group":
            packets = {c["post"]: mc.inputs(c) for c in cases}
            jobs = [
                (f"{p}-{i}", job)
                for p, data in packets.items()
                for i, job in enumerate(data[4])
            ]
            tick = time.monotonic()
            list(pool.map(query, jobs))
            clock["infer"] = time.monotonic() - tick
            write(DEST / "group-clock.json", clock)

        def build(c):
            if name not in FIXED:
                return adaptive(c, name)
            tick = time.monotonic()
            jobs = fixed(c, name, packets)
            elapsed = time.monotonic() - tick
            r = execute(
                read(Path(c["path"]) / "plan.json"), study.repo_for(c), {name: jobs}
            )[name]
            write(DEST / c["case"] / (name + ".json"), r)
            print(name, c["case"], round(r["wall_seconds"], 1), flush=True)
            return elapsed

        tick = time.monotonic()
        clock["ordering"] = sum(pool.map(build, cases))
        clock["batch"] = time.monotonic() - tick
        write(DEST / (name + "-clock.json"), clock)
        print(name, clock, flush=True)


if __name__ == "__main__":
    for arm in sys.argv[1:] or ARMS:
        assert arm in ARMS
        run(arm)
