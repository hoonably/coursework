"""Verify the paper against native runs and replay the paired feedback ablations."""

import argparse
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from capped import plan, start
from compact import init
from rounds import (
    OUT,
    finish,
    observations,
    probe,
    read,
    schedule,
    study,
    with_prior,
    write,
)
from verify import references, score_filters

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "report/final"
NAMES = [
    "parent",
    "overlap",
    "retrieval",
    "group",
    "file",
    "adaptive",
    "wide",
    "compact",
    "broad",
]
LABEL = [
    "ReMT ordering",
    "Patch word overlap",
    "REPiR",
    "Group scoring",
    "File ranking",
    "Retrieval (Compact)",
    "Retrieval (Broad)",
    "DeltaAgents--Compact",
    "DeltaAgents--Broad",
]
SIGNALS = ("static", "advice", "evidence", "full")


def paths(root, arm):
    if arm == "broad":
        return root / "matched-broad", ["native1", "native2"], "clock"
    if arm == "compact":
        return root, ["live-1", "live-2"], "compact-clock"
    if arm == "file":
        return root, ["file"], "control-clock"
    return (
        root / "comparators",
        ([arm + "1", arm + "2"] if arm in ("adaptive", "wide") else [arm]),
        arm + "-clock",
    )


def pairs(record):
    return {(m, t) for m, ts in record["tests"].items() for t in ts}


def replay(x, arm, folder, runs, ref):
    """Rebuild four schedules from the same probe before scoring any of them."""
    if arm == "compact":

        def ranks(stage):
            scores = {}
            for k in ("mutants", "tests"):
                top = read(folder / f"live-{k}{stage}.json")["answer"]["top"]
                n = min(40, len(x["ms"] if k == "mutants" else x[k]))
                order = list(dict.fromkeys(top))[:n]
                scores[k] = [
                    9 - 5 * order.index(i) / n if i in order else 1 for i in x[k]
                ]
            return scores

        x["prior"], revised = ranks(0), ranks(1)
        cheap = x["plan"]["language"] == "C"
        p = start(x, 0.18, 0.75 if cheap else 0.35, 50 if cheap else 10)
    else:

        def grades(prefix, kind, size):
            res = {}
            for pos in range(0, len(x[kind]), size):
                res.update(
                    read(folder / f"{prefix}{kind}{pos}.json")["answer"]["scores"]
                )
            return [res[str(i)] for i in x[kind]]

        with_prior(
            x, {k: grades("", k, n) for k, n in [("mutants", 44), ("tests", 36)]}
        )
        revised = {
            k: grades("broad-", k, n) for k, n in [("mutants", 65), ("tests", 60)]
        }
        p = probe(x)
    assert schedule(x, p) == runs[0]["tests"]
    obs = observations(x, p, runs[0])
    scores = {}
    for signal in SIGNALS:
        ranks = revised if signal in ("advice", "full") else x["prior"]
        events = obs if signal in ("evidence", "full") else {}
        seq = (
            plan(x, p, events, ranks, 0.55, 2, 20 if cheap else 10)
            if arm == "compact"
            else finish(x, p, events, ranks)
        )
        assert len(seq) == x["b"] and seq[: len(p)] == p
        if signal == "full":
            assert schedule(x, seq[len(p) :]) == runs[1]["tests"]
        hits = pairs({"tests": schedule(x, seq)}) & ref
        scores[signal] = [len({m for m, t in hits}), len(hits)]
    return scores


def summarize(rows):
    valid = [r for r in rows if r["w"]]
    return dict(
        mutants=sum(r["m"] for r in rows),
        witnesses=sum(r["hits"] for r in rows),
        recall=100 * mean(r["hits"] / r["w"] for r in valid),
    )


def calculate(root, partial=False):
    data, methods, ablations = {}, {}, {}
    for c in study.cases():
        src, raw, pre, post, labels = references(c)
        tests = {t for t, v in raw["original"].items() if v is not None}
        ref = {
            (m, t) for m, row in labels.items() for t in row["witnesses"] if t in tests
        }
        n = len(src["candidates"])
        case = dict(
            project=c["project"],
            candidates=n,
            positive=len({m for m, t in ref}),
            witnesses=len(ref),
            budget=min(20, n) * ((len(tests) + 3) // 4),
        )
        data[c["case"]] = case, c, ref, pre, post
    cases = {k: v[0] for k, v in data.items()}
    assert [
        sum(c[k] for c in cases.values())
        for k in ("candidates", "positive", "witnesses", "budget")
    ] == [1488, 59, 1153, 14038]
    assert sum(c["witnesses"] > 0 for c in cases.values()) == 13 and len(data) == 20
    for arm in NAMES:
        base, names, clock = paths(root, arm)
        path = base / (clock + ".json")
        if partial and (
            not path.exists()
            or not all((base / k / (names[-1] + ".json")).exists() for k in data)
        ):
            continue
        times = read(path)
        stats = Counter()
        rows = {}
        for k, (case, c, ref, pre, post) in data.items():
            folder = base / k
            runs = [read(folder / (n + ".json")) for n in names]
            used, hits, stages = set(), set(), []
            split = [[0, 0] for _ in range(3)]
            for j, r in enumerate(runs):
                pp = pairs(r)
                assert not used & pp
                used.update(pp)
                counts = score_filters(pre, post, r)
                assert (
                    counts["scheduled"] == len(pp) == sum(map(len, r["tests"].values()))
                )
                actual = {
                    (m, t)
                    for m, t in pp & ref
                    if r["mutants"][m]["outcomes"].get(t)
                    == post["mutants"][m]["outcomes"][t]
                    and r["original"].get(t) == post["original"][t]
                }
                assert len(actual) == counts["observed_witness_pairs"]
                if j == 1:
                    seen = {m for m, t in used - pp}
                    positive = {m for m, t in hits}
                    for m, t in pp:
                        bucket = 0 if m in positive else 1 if m in seen else 2
                        split[bucket][0] += 1
                        split[bucket][1] += int((m, t) in actual)
                    assert sum(v[1] for v in split) == len(actual)
                hits.update(actual)
                stages.append([len(r["tests"]), len(pp), len(actual)])
                stats.update(
                    {
                        f: counts[f]
                        for f in (
                            "scheduled",
                            "returned",
                            "rerun_comparable",
                            "rerun_disagreements",
                        )
                    }
                )
                stats.update(cpu=r["wall_seconds"], builds=len(r["tests"]))
            assert len(used) == case["budget"]
            row = rows[k] = dict(
                m=len({m for m, t in hits}),
                found_ids=sorted({m for m,t in hits}),
                hits=len(hits),
                w=len(ref),
                rounds=stages,
                allocation=split,
                distinct=len({m for m, t in used}),
            )
            if arm in ("compact", "broad"):
                row["ablation"] = replay(init(c), arm, folder, runs, ref)
                assert row["ablation"]["full"] == [row["m"], row["hits"]]
        inf = sum(t for key, t in times.items() if key.startswith("infer"))
        summary = dict(
            **summarize(rows.values()),
            **stats,
            llm=inf,
            total=stats["cpu"] + inf,
            elapsed=sum(v for k, v in times.items() if k != "ordering"),
        )
        print(
            arm,
            *(
                round(summary[j], 2)
                for j in (
                    "mutants",
                    "witnesses",
                    "recall",
                    "llm",
                    "cpu",
                    "total",
                    "elapsed",
                    "builds",
                    "returned",
                    "rerun_disagreements",
                )
            ),
        )
        methods[arm] = dict(summary=summary, rows=rows)
        if arm in ("compact", "broad"):
            ablations[arm] = {}
            for signal in SIGNALS:
                ablations[arm][signal] = summarize(
                    [
                        dict(
                            m=r["ablation"][signal][0],
                            hits=r["ablation"][signal][1],
                            w=r["w"],
                        )
                        for r in rows.values()
                    ]
                )
                print(signal, ablations[arm][signal])
    return dict(cases=cases, methods=methods, ablations=ablations)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--live",
        action="store_true",
        help="Use DELTA_RUN_DIR instead of the bundled observations",
    )
    p.add_argument(
        "--write",
        action="store_true",
        help="Refresh the numeric source used by the figures and tables",
    )
    args = p.parse_args()
    with TemporaryDirectory() as d:
        if args.live or args.partial:
            results = calculate(OUT, args.partial)
        else:
            with tarfile.open(HERE / "paper-runs.tar.gz") as f:
                f.extractall(d, filter="data")
            results = calculate(Path(d))
        if args.partial:
            write(OUT / "preview.json", results)
            return
        path = HERE / "results.json"
        if args.write:
            write(path, results)
        else:
            assert read(path) == results, "Published results differ from the replay"


if __name__ == "__main__":
    main()
