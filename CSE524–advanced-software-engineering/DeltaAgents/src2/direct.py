"""Five-call loop with test overrides and explicit kill predictions."""

from compact import init, rank, cpu
from rounds import OUT, study, ask, reflect, observations, write
from capped import start, plan
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import tempfile
import time
from pathlib import Path


def tests(x, chosen, prev, feedback, prefix="direct-"):
    # Base list plus one preferred run and one boundary prediction per mutant.
    T = x["T"]
    info = {
        m: dict(
            edit=x["mutants"][m][:6],
            parent_kills=sorted(x["killed"][m]),
            already_run=[t for i, t in prev if i == m],
        )
        for m in sorted(chosen)
    }
    task = """Rank the tests from most promising to least for this diff. For each listed mutant, supply one preferred untried test to run, then one different, untried borderline test to predict without running. Predict 1 if this second test will kill the current mutant, 0 for survival. Use parent kills, code and feedback. Return {"top":[up to 32 distinct integer test IDs best first],"choices":{"mutant_id":[preferred_id,prediction_id,0 or 1],...}}. Use exact integer IDs; include every mutant. Omit a choice only if no untried tests remain."""

    def valid(a):
        return (
            isinstance(a.get("top"), list)
            and len(a["top"]) > 0
            and all(type(t) == int and 0 <= t < T for t in a["top"])
            and isinstance(a.get("choices"), dict)
        )

    a = ask(
        x["folder"],
        prefix + "tests" + str(int(bool(prev))),
        task,
        dict(
            diff=x["patch"],
            mutants=info,
            tests={i: str(v)[:240] for i, v in x["tests"].items()},
            feedback=feedback,
        ),
        valid,
    )
    order = list(dict.fromkeys(a["top"]))[:32]
    scores = [
        9 - 4 * order.index(t) / len(order) if t in order else 1 for t in x["tests"]
    ]
    bonus = {}
    pred = {}
    for m in chosen:
        v = a["choices"].get(str(m))
        if not isinstance(v, list) or len(v) != 3 or any(type(i) != int for i in v):
            continue
        p, q, b = v
        if p in x["known"][m] and (m, p) not in prev:
            bonus[m, p] = 3
        if q != p and b in (0, 1) and q in x["known"][m] and (m, q) not in prev:
            bonus[m, q] = -50
            pred[m, q] = b
    return scores, bonus, pred


def step(x, stage):
    # The mutant shortlist does not depend on the test grades of that round.
    is_c = x["plan"]["language"] == "C"
    if stage == 1:
        prior = x["prior"] = dict(
            mutants=rank(x, "mutants", prefix="direct-"), tests=[0] * x["T"]
        )

        def select(extra):
            return start(x, 0.18, 0.72 if is_c else 0.35, 36 if is_c else 8, extra)

        prev = []
        fb = {}
    else:
        prev = x["pairs"]
        o = observations(x, prev, x["one"])
        fb = reflect(x, prev, o, "direct-")
        prior = dict(
            mutants=rank(x, "mutants", fb["mutants"], "direct-"), tests=[0] * x["T"]
        )

        def select(extra):
            return plan(x, prev, o, prior, 0.35, 2, 18 if is_c else 9, extra)[
                len(prev) :
            ]

    # Send all shortlisted mutants, including those with little remaining budget.
    candidates = set(m for m, t in select({}))
    prior["tests"], bonus, pred = tests(x, candidates, prev, fb.get("tests"))
    run = select(bonus)
    x["pairs" if stage == 1 else "next"] = run
    forecasts = [[m, t, b] for (m, t), b in pred.items() if (m, t) not in run]
    write(x["folder"] / f"direct-plan{stage}.json", dict(run=run, predict=forecasts))
    if stage == 2:
        write(x["folder"] / "direct-arms.json", dict(full=prev + run))


def run():
    jobs = [init(c) for c in study.cases()]
    if any(list(x["folder"].glob("direct-*.json")) for x in jobs):
        raise RuntimeError("Timing requires a fresh direct run")
    stats = {}
    with ExitStack() as stack:
        for x in jobs:
            x["tmp"] = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for k in [1, 2]:
            for label, fn in [
                ("infer", lambda x: step(x, k)),
                ("cpu", lambda x: cpu(x, k, "direct-")),
            ]:
                tic = time.monotonic()
                with ThreadPoolExecutor(8) as pool:
                    list(pool.map(fn, jobs))
                stats[label + str(k)] = time.monotonic() - tic
                print(stats, flush=True)
                write(OUT / "direct-clock.json", stats)


if __name__ == "__main__":
    run()
