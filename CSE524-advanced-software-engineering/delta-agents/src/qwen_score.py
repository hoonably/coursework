"""Offline audit of 20-commit executions and skipped outcomes, using a common full reference."""

from collections import Counter
from statistics import mean

from compact import init
from rounds import OUT, read, study, write
from tables import pairs
from verify import references, score_filters


def score(c, method):
    k = c["case"]
    _plan, raw, pre, post, labels = references(c)
    truth = {
        (m, t)
        for m, v in labels.items()
        for t in v["witnesses"]
        if raw["original"].get(t) is not None
    }
    record = read(OUT / "comparators" / k / (method + ".json"))
    observed = score_filters(pre, post, record)
    counts = Counter({key: observed[key] for key in
                      ("scheduled", "rerun_comparable", "rerun_disagreements")})
    scheduled = pairs(record)
    hits = {(m, t) for m, t in scheduled & truth
            if record["original"].get(t) == post["original"][t]
            and record["mutants"][m]["outcomes"].get(t) == post["mutants"][m]["outcomes"][t]}
    assert len(hits) == observed["observed_witness_pairs"]
    assert len(scheduled) == init(c)["b"] == counts["scheduled"]
    counts.update(candidates=len(labels), positive=len({m for m, _ in truth}),
                  reference=len(truth), tested=len({m for m, _ in scheduled}),
                  found=len({m for m, _ in hits}), hits=len(hits))
    return counts


def main():
    report = {}
    read_budget = {c["case"]: init(c)["b"] for c in study.cases()}
    for name in ("parent", "overlap", "retrieval", "group"):
        timing = OUT / "comparators" / (name + "-clock.json")
        rows = {c["case"]: score(c, name) for c in study.cases()}
        totals = sum(rows.values(), Counter())
        assert (
            len(rows),
            totals["scheduled"],
            totals["positive"],
            totals["reference"],
            totals["candidates"],
        ) == (20, 14038, 59, 1153, 1488)
        clock = read(timing)
        calls = (OUT / "comparators/answers").glob("*.json") if name == "group" else []
        for path in calls:
            data = read(path)
            totals.update(
                requests=1,
                input_tokens=data["usage"]["prompt_tokens"],
                output_tokens=data["usage"]["completion_tokens"],
            )
        summary = dict(
            totals,
            mutant_recall=100 * totals["found"] / 59,
            mean_pair_recall=mean(
                100 * x["hits"] / x["reference"]
                for x in rows.values()
                if x["reference"]
            ),
            seconds=clock["batch"] + clock.get("infer", 0),
        )
        assert totals["rerun_disagreements"] == 0
        assert all(row["scheduled"] == read_budget[k] for k, row in rows.items())
        print(name, summary, flush=True)
        report[name] = {"summary": summary, "clock": clock, "rows": rows}
    write(OUT / "scores.json", report)


if __name__ == "__main__":
    main()
