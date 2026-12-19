"""Score frozen plans after selection. Every arm uses the same full reference."""

from pathlib import Path
import json
import sys
import statistics
import math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study

read = study.read
out = ROOT / ".local/src2"
base = read(study.WORK / "schedules.json")
original = {
    r["commit"]: r["native"] for r in read(study.REPORT / "results.json")["cases"]
}


def score(model):
    rows = []
    for c in study.cases():
        d = Path(c["path"])
        key = c["post"]
        f = out / model / key / "schedule.json"
        pre = read(d / "initial/pre.json")
        tests = {t for t, v in pre["original"].items() if v is not None}
        labels = read(d / "labels.json")
        ref = {(m, t) for m, r in labels.items() for t in r["witnesses"] if t in tests}
        budget = min(20, len(labels)) * math.ceil(len(tests) / 4)

        def count(pairs):
            assert pairs.keys() <= labels.keys()
            flat = {(m, t) for m, ts in pairs.items() for t in ts}
            assert len(flat) == sum(map(len, pairs.values())) == budget
            assert all(t in tests for _, t in flat)
            hits = flat & ref
            return [len({m for m, t in hits}), len(hits)]

        r = dict(
            case=c["case"],
            budget=budget,
            truth=[len({m for m, t in ref}), len(ref)],
            baseline=count(base[key][model + "_only"]),
        )
        record = original[key][model + "_only"]
        r["report"] = [record["relevant_observed"], record["observed_witness_pairs"]]
        if f.exists():
            x = read(f)
            r.update(
                agents=count(x["final"]), filled=sum(y["filled"] for y in x["rounds"])
            )
            verify = f.with_name("verification.json")
            if verify.exists():
                replay = read(verify)
                counts = replay["counts"]
                assert counts["scheduled"] == budget
                r["native"] = [
                    counts["relevant_observed"],
                    counts["observed_witness_pairs"],
                ]
                r["valid"] = counts["rerun_comparable"]
                r["disagreements"] = counts["rerun_disagreements"]
                r["errors"] = replay["errors"]
        rows.append(r)
    print(
        model,
        "completed",
        sum("agents" in r for r in rows),
        "budget",
        sum(r["budget"] for r in rows),
        "filled",
        sum(r.get("filled", 0) for r in rows),
    )
    print(
        "native checks",
        sum("native" in r for r in rows),
        "valid",
        sum(r.get("valid", 0) for r in rows),
        "disagreements",
        sum(r.get("disagreements", 0) for r in rows),
        "errors",
        sum(r.get("errors", 0) for r in rows),
    )
    assert len(rows) == 20 and sum(r["budget"] for r in rows) == 14038
    for name in ["truth", "baseline", "report", "agents", "native"]:
        if not all(name in r for r in rows):
            continue
        print(
            name,
            sum(r[name][0] for r in rows),
            sum(r[name][1] for r in rows),
            round(
                100
                * statistics.mean(
                    r[name][1] / r["truth"][1] for r in rows if r["truth"][1]
                ),
                2,
            ),
        )
    (out / (model + ".json")).write_text(json.dumps(rows, indent=2))


for m in ["sol", "qwen8"]:
    score(m)
