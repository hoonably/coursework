"""Re-rank after the same first executions, withholding their outcomes from Sol."""

from direct import init, rank, tests, write, plan, observations
from rounds import read, batch


def mask(c):
    x = init(c)
    f = x["folder"]
    prev = list(map(tuple, read(f / "direct-plan1.json")["run"]))
    o = observations(x, prev, read(f / "direct-1.json"))
    x["prior"] = dict(mutants=rank(x, "mutants", prefix="direct-"), tests=[0] * x["T"])
    first_ids = set(m for m, t in prev)
    x["prior"]["tests"] = tests(x, first_ids, [], None)[0]
    rev = dict(mutants=rank(x, "mutants", prefix="mask-"), tests=[0] * x["T"])
    arms = {}
    for name, obs in [("static", {}), ("evidence", o)]:

        def select(extra):
            return plan(
                x,
                prev,
                obs,
                rev,
                0.35,
                2,
                18 if x["plan"]["language"] == "C" else 9,
                extra,
            )

        rev["tests"] = [0] * x["T"]
        candidates = set(m for m, t in select({})[len(prev) :])
        rev["tests"], bonus, _ = tests(x, candidates, prev, None, "mask-" + name)
        arms[name] = select(bonus)
    write(f / "mask.json", arms)
    print(c["case"], flush=True)


if __name__ == "__main__":
    batch(mask)
