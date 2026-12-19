"""Limit build fan-out to 20 mutants per round. Sweep allocation via outcome replay."""

from collections import Counter
from rounds import prepare, study, OUT, read, write, observations, hit, jitter
import sys
import math


def start(x, frac=0.18, mix=0.5, cap=20, extra=None):
    n = max(min(cap, len(x["ms"]), x["b"] // 2), int(frac * x["b"]))
    scores = x["prior"]

    def priority(m):
        prior = math.sqrt(len(x["killed"][m]) / x["T"])
        return (1 - mix) * scores["mutants"][m] / 9 + mix * prior

    chosen = sorted(x["ms"], key=lambda m: (-priority(m), m))[:cap]

    def test(m, t):
        return (
            (extra or {}).get((m, t), 0)
            + scores["tests"][t]
            + (1.5 if x["plan"]["language"] == "C" else -4) * (t in x["killed"][m])
            + 0.05 * jitter(m, t)
        )

    rows = {m: sorted(x["known"][m], key=lambda t: -test(m, t)) for m in chosen}
    pairs = [(m, r[j]) for j in range(x["T"]) for m, r in rows.items() if j < len(r)][
        :n
    ]
    assert len(pairs) == n
    return pairs


def plan(x, pairs, o, rev, weight=0.5, spread=2.0, cap2=20, extra=None):
    # Keep observed witnesses, then alternate new and historically active sites.
    before = x["prior"]
    ms, ts = (
        [a * (1 - weight) + b * weight for a, b in zip(before[k], rev[k])]
        for k in ["mutants", "tests"]
    )
    hits = Counter()
    seen = Counter()
    th = Counter()
    tc = Counter()
    pos = Counter()
    for (m, t), s in o.items():
        if "?" in s:
            continue
        seen[m] += 1
        tc[t] += 1
        if hit(s):
            hits[m] += 1
            th[t] += 1
            pos[t in x["killed"][m]] += 1
    T = x["T"]

    def value(m):
        return (
            ms[m]
            + 4 * math.sqrt(len(x["killed"][m]) / T)
            + 11 * bool(hits[m])
            + 6 * hits[m] / (1 + seen[m])
            - 1.5 * bool(seen[m] and not hits[m])
        )

    chosen = sorted(x["ms"], key=lambda m: (-value(m), m))[:cap2]
    prior = 1.5 if x["plan"]["language"] == "C" else -5
    if sum(hits.values()) >= 3:
        prior += 3 * (pos[True] - pos[False]) / sum(hits.values())

    def rank(m, t):
        return (
            (extra or {}).get((m, t), 0)
            + ts[t]
            + prior * (t in x["killed"][m])
            + 2 * th[t] / (tc[t] + 1)
            + 0.05 * jitter(m, t)
        )

    exclude = set(pairs)
    ranked = []
    for m in chosen:
        tests = sorted(
            [(rank(m, t), t) for t in x["known"][m] if (m, t) not in exclude],
            reverse=True,
        )
        ranked.extend(
            (s + 0.68 * value(m) - spread * j / T, m, t)
            for j, (s, t) in enumerate(tests)
        )
    ranked.sort(reverse=True)
    result = pairs + [(m, t) for s, m, t in ranked[: x["b"] - len(pairs)]]
    assert len(result) == x["b"]
    return result


def sweep():
    from evaluate_rounds import truth, metric, report, schedule

    rows = []
    for c in study.cases():
        x = prepare(c)
        ref = truth(x)
        result = {"all": [len({m for m, t in ref}), len(ref)]}
        simulated = read(x["p"] / "initial/post.json")
        for cap, frac in [
            (cap, f) for cap in (20, 40, 60) for f in (0.1, 0.18, 0.32, 0.5)
        ]:
            for mix in [0, 0.3, 0.5, 0.75, 1]:
                pairs = start(x, frac, mix, cap)
                o = observations(x, pairs, simulated)
                jobs = schedule(x, plan(x, pairs, o, x["prior"]))
                result[str((cap, frac, mix))] = metric(x, jobs, ref)
        rows.append(dict(case=c["case"], budget=x["b"], scores=result))
    report(rows)
    write(OUT / "pilot-grid.json", rows)


if __name__ == "__main__" and sys.argv[1] == "sweep":
    sweep()
