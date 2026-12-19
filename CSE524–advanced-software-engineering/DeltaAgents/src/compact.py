"""Five Sol calls per commit. Preserve one native build across the two rounds."""

from rounds import load, write, ask, OUT, study, schedule, observations, reflect
from capped import start, plan
from filtering import JavaSuite, CoreSuite
import tempfile
import time
import math
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack


def rank(x, kind, fb=None, prefix="live-"):
    data = x[kind]
    if kind == "mutants":
        inputs = {
            i: [*v[:5], v[5][:225], *v[-2:]] for i, v in data.items() if i in x["ms"]
        }
        spec = "Choose mutants whose effects can propagate through this patch. Rows: file, function, line, operator, replacement, context, parent kills, known tests."
    else:
        inputs = {i: str(v)[:245] for i, v in data.items()}
        spec = "Prioritize existing tests exercising the changed behavior. Consider option arguments, error handling, boundary values and test assertions."
    n = min(40, len(inputs))
    task = (
        spec
        + f' Return {{"top":[integer IDs in order]}} containing the {n} most promising distinct supplied IDs. No prose.'
    )

    def valid(a):
        v = a.get("top")
        return (
            isinstance(v, list)
            and all(type(i) == int and i in inputs for i in v)
            and len(set(v)) >= min(n, math.ceil(0.75 * n))
        )

    a = ask(
        x["folder"],
        prefix + kind + str(int(fb is not None)),
        task,
        dict(diff=x["patch"], feedback=fb, candidates=inputs),
        valid,
    )
    order = list(dict.fromkeys(a["top"]))[:n]
    return [9 - 5 * order.index(i) / n if i in order else 1 for i in data]


def init(c):
    x = load(c)
    x["T"] = len(x["ts"])
    x["ms"] = {m for m in x["mutants"] if x["known"][m]}
    x["tscore"] = {(m, t) for m in x["ms"] for t in x["known"][m]}
    return x


def first(x):
    x["prior"] = {k: rank(x, k) for k in ["mutants", "tests"]}
    cheap = x["plan"]["language"] == "C"
    x["pairs"] = start(x, 0.18, 0.75 if cheap else 0.35, 50 if cheap else 10)


def second(x):
    p = x["pairs"]
    o = observations(x, p, x["one"])
    fb = reflect(x, p, o, "live-")
    rev = {k: rank(x, k, fb[k]) for k in ["mutants", "tests"]}
    arms = {}
    for name, obs, r in [
        ("static", {}, x["prior"]),
        ("advice", {}, rev),
        ("evidence", o, x["prior"]),
        ("full", o, rev),
    ]:
        arms[name] = plan(
            x, p, obs, r, 0.55, 2, 20 if x["plan"]["language"] == "C" else 10
        )
    write(x["folder"] / "live-arms.json", arms)
    x["next"] = arms["full"][len(p) :]


def cpu(x, stage, prefix="live-"):
    jobs = schedule(x, x["pairs" if stage == 1 else "next"])
    tic = time.monotonic()
    if stage == 1:
        cls = CoreSuite if x["plan"]["language"] == "C" else JavaSuite
        runner = x["runner"] = cls(x["plan"], x["repo"], "post", x["tmp"])
        x["orig"] = runner.observe()
    else:
        runner = x["runner"]
    r = dict(
        original=x["orig"], mutants={}, tests=jobs, setup_seconds=time.monotonic() - tic
    )
    byid = {v["id"]: v for v in x["rows"]}
    for m, ts in jobs.items():
        out = {"outcomes": {}}
        try:
            out["outcomes"] = runner.observe(byid[m], set(ts))
            assert out["outcomes"].keys() <= set(ts)
        except (RuntimeError, subprocess.SubprocessError) as e:
            out["error"] = type(e).__name__
        r["mutants"][m] = out
    if stage == 2 and isinstance(runner, CoreSuite):
        runner.close()
    r["wall_seconds"] = time.monotonic() - tic
    if stage == 1:
        x["one"] = r
    write(x["folder"] / f"{prefix}{stage}.json", r)
    print(stage, x["c"]["case"], len(jobs), round(r["wall_seconds"], 1), flush=True)


def run():
    jobs = [init(c) for c in study.cases()]
    if any(list(x["folder"].glob("live-*.json")) for x in jobs):
        raise RuntimeError("Timing requires a fresh compact run")
    stats = {}
    with ExitStack() as stack:
        for x in jobs:
            x["tmp"] = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for label, fn, workers in [
            ("infer1", first, 8),
            ("cpu1", lambda x: cpu(x, 1), 8),
            ("infer2", second, 8),
            ("cpu2", lambda x: cpu(x, 2), 8),
        ]:
            tic = time.monotonic()
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(fn, jobs))
            stats[label] = time.monotonic() - tic
            print(stats, flush=True)
            write(OUT / "compact-clock.json", stats)


if __name__ == "__main__":
    run()
