"""Score already scheduled pairs using the common stable reference."""

from rounds import OUT, read, write, study, prepare, schedule
from verify import references, score_filters
import statistics
from collections import Counter


def truth(x):
    labels = read(x["p"] / "labels.json")
    return {(m, t) for m, r in labels.items() for t in r["witnesses"] if t in x["ts"]}


def metric(x, jobs, ref):
    pairs = {(m, t) for m, row in jobs.items() for t in row}
    assert sum(map(len, jobs.values())) == len(pairs) == x["b"]
    found = pairs & ref
    return [len({m for m, t in found}), len(found)]


def report(rows):
    print("cases", len(rows), "budget", sum(r["budget"] for r in rows))
    for k in rows[0]["scores"]:
        if not all(k in r["scores"] for r in rows):
            continue
        print(
            k,
            sum(r["scores"][k][0] for r in rows),
            sum(r["scores"][k][1] for r in rows),
            round(
                statistics.mean(
                    r["scores"][k][1] / r["scores"]["all"][1]
                    for r in rows
                    if r["scores"]["all"][1]
                )
                * 100,
                2,
            ),
        )


def native_score(x, arms, name, one, two):
    plan, _, pre, post, _ = references(x["c"])
    rs = [read(x["folder"] / (n + ".json")) for n in (one, two)]
    by_pair = set()
    found = set()
    stats = Counter()
    for r in rs:
        counts = score_filters(pre, post, r)
        for k in [
            "scheduled",
            "returned",
            "rerun_comparable",
            "rerun_disagreements",
            "observed_witness_pairs",
        ]:
            stats[k] += counts[k]
        stats["errors"] += sum("error" in rec for rec in r["mutants"].values())
        for m, tests in r["tests"].items():
            for t in tests:
                assert (m, t) not in by_pair
                by_pair.add((m, t))
                v = post["mutants"][m]["outcomes"].get(t)
                old = pre["mutants"][m]["outcomes"].get(t)
                orig = post["original"].get(t)
                if (
                    None not in (old, orig, v)
                    and v != old
                    and v != orig
                    and v == r["mutants"][m]["outcomes"].get(t)
                    and orig == r["original"].get(t)
                ):
                    found.add(m)
    assert by_pair == {
        (m, t) for m, tests in schedule(x, arms[name]).items() for t in tests
    }
    return [len(found), stats["observed_witness_pairs"]], stats


def evaluate():
    base = read(study.WORK / "schedules.json")
    rows = []
    stats = Counter()
    for c in study.cases():
        f = OUT / c["case"]
        if not (f / "arms.json").exists():
            continue
        x = prepare(c)
        ref = truth(x)
        scores = {
            "all": [len({m for m, t in ref}), len(ref)],
            "file": metric(x, base[c["post"]]["sol_only"], ref),
        }
        arms = read(f / "arms.json")
        for k, pairs in arms.items():
            scores[k] = metric(x, schedule(x, list(map(tuple, pairs))), ref)
        if (f / "native2.json").exists():
            scores["native"], cnt = native_score(
                x, arms, "hybrid", "native1", "native2"
            )
            stats.update(cnt)
        rows.append(dict(case=c["case"], budget=x["b"], scores=scores))
        if ref:
            print(c["case"], *(f"{k}:{m}/{t}" for k, (m, t) in scores.items()))
    report(rows)
    print(stats)
    if len(rows) == 20:
        write(OUT / "scores.json", rows)


def compact_score():
    rows = []
    stats = Counter()
    for c in study.cases():
        x = prepare(c)
        f = x["folder"]
        if not (f / "live-arms.json").exists():
            continue
        ref = truth(x)
        scores = {"all": [len({m for m, t in ref}), len(ref)]}
        arms = read(f / "live-arms.json")
        for k, pairs in arms.items():
            scores[k] = metric(x, schedule(x, pairs), ref)
        if (f / "live-2.json").exists():
            scores["native"], cnt = native_score(x, arms, "full", "live-1", "live-2")
            stats.update(cnt)
        rows.append(dict(case=c["case"], budget=x["b"], scores=scores))
        if ref:
            print(c["case"], *(f"{k}:{m}/{t}" for k, (m, t) in scores.items()))
    if rows:
        report(rows)
    print(stats)
    if len(rows) == 20:
        write(OUT / "compact-scores.json", rows)


def extra_score():
    rows = []
    pred = Counter()
    control = Counter()
    stats = Counter()
    for c in study.cases():
        f = OUT / c["case"]
        x = prepare(c)
        ref = truth(x)
        scores = {"all": [len({m for m, t in ref}), len(ref)]}
        if (f / "file.json").exists():
            r = read(f / "file.json")
            _, _, pre, post, _ = references(c)
            counts = score_filters(pre, post, r)
            assert counts["scheduled"] == x["b"]
            scores["fresh_file"] = [
                counts["relevant_observed"],
                counts["observed_witness_pairs"],
            ]
            control.update(
                {
                    k: counts[k]
                    for k in ["returned", "rerun_comparable", "rerun_disagreements"]
                }
            )
            control["cpu"] += r["wall_seconds"]
        if (f / "mask.json").exists():
            for name, seq in read(f / "mask.json").items():
                scores["direct-" + name] = metric(x, schedule(x, seq), ref)
        if (f / "direct-arms.json").exists():
            arms = read(f / "direct-arms.json")
            scores["direct-plan"] = metric(x, schedule(x, arms["full"]), ref)
            if (f / "direct-2.json").exists():
                scores["direct"], cnt = native_score(
                    x, arms, "full", "direct-1", "direct-2"
                )
                stats.update(cnt)
                _, _, pre, post, _ = references(c)
                run = set(map(tuple, arms["full"]))
                choices = {
                    (m, t): b
                    for j in (1, 2)
                    for m, t, b in read(f / f"direct-plan{j}.json")["predict"]
                    if (m, t) not in run
                }
                pred["choices"] += len(choices)
                for (m, t), b in choices.items():
                    mid = x["rows"][m]["id"]
                    u = x["ts"][t]
                    a = post["mutants"][mid]["outcomes"].get(u)
                    orig = post["original"].get(u)
                    parent = pre["mutants"][mid]["outcomes"].get(u)
                    if None in (a, orig, parent):
                        continue
                    pred["known"] += 1
                    pred["error"] += int(b != (a != orig))
                    pred["reuse_error"] += int(
                        (parent != pre["original"][u]) != (a != orig)
                    )
        rows.append(dict(case=c["case"], budget=x["b"], scores=scores))
    report(rows)
    if all("fresh_file" in r["scores"] for r in rows):
        inf = read(OUT / "control-clock.json")["infer"]
        print("fresh file:", control, inf, inf + control["cpu"])
    print("direct:", stats, pred)
    write(OUT / "extra-scores.json", rows)


if __name__ == "__main__":
    evaluate()
    compact_score()
    extra_score()
