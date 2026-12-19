"""Offline audit of 20-commit executions and skipped outcomes, using a common full reference."""

from collections import Counter
from statistics import mean

from compact import init
from rounds import OUT, hit, observations, read, study, write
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
    agent = method == "agents"
    folder = OUT / ("agents" if agent else "comparators") / k
    records = (
        [read(folder / f"live-{i}.json") for i in (1, 2)]
        if agent
        else [read(folder / (method + ".json"))]
    )
    observed = set()
    scheduled = set()
    counts = Counter()
    for record in records:
        data = score_filters(pre, post, record)
        counts.update(
            {
                j: data[j]
                for j in ("scheduled", "rerun_comparable", "rerun_disagreements")
            }
        )
        batch = pairs(record)
        assert not batch & scheduled
        scheduled.update(batch)
        found = {
            (m, t)
            for m, t in batch & truth
            if record["original"].get(t) == post["original"][t]
            and record["mutants"][m]["outcomes"].get(t)
            == post["mutants"][m]["outcomes"][t]
        }
        assert len(found) == data["observed_witness_pairs"]
        observed.update(found)
    x = init(c)
    assert len(scheduled) == x["b"] == counts["scheduled"]
    counts.update(
        candidates=len(labels),
        positive=len({m for m, t in truth}),
        reference=len(truth),
        tested=len({m for m, t in scheduled}),
        found=len({m for m, t in observed}),
        hits=len(observed),
    )
    if agent:
        actions = read(folder / "actions.json")
        selected = read(folder / "selection.json")["selected"]
        assert {(i, j) for i, j, _, _ in actions} == {
            (i, j) for i in selected for j in x["known"][i]
        }
        executed = set()
        first = []
        initial = pairs(records[0])
        for i, j, priority, action in actions:
            m = x["rows"][i]["id"]
            t = x["ts"][j]
            assert action in ("E", "K", "S", "R") and 0 <= priority <= 9
            if action == "E":
                counts["executed_score_zero"] += int(priority == 0)
                executed.add((m, t))
                if (m, t) in initial:
                    first.append((i, j))
                continue
            kind = "reuse" if action == "R" else "predict"
            counts[kind] += 1
            orig = post["original"].get(t)
            new = post["mutants"][m]["outcomes"].get(t)
            old = pre["mutants"][m]["outcomes"].get(t)
            if None in (orig, new, old, pre["original"].get(t)):
                continue
            oldkill = old != pre["original"][t]
            pred = oldkill if action == "R" else action == "K"
            counts[kind + "_scored"] += 1
            counts[kind + "_errors"] += int(pred != (new != orig))
            counts["all_reuse_errors"] += int(oldkill != (new != orig))
        assert len(actions) == len({(i, j) for i, j, _, _ in actions})
        assert executed == scheduled
        shown = {
            pair for pair, v in observations(x, first, records[0]).items() if hit(v)
        }
        assert shown == set(map(tuple, read(folder / "feedback.json")))
        counts["feedback_pairs"] = len(shown)
        counts["feedback_commits"] = int(bool(shown))
        counts["selected"] = len(selected)
        counts["selected_positive"] = len(
            {m for m, t in truth} & {x["rows"][i]["id"] for i in selected}
        )
    return counts


def main():
    report = {}
    read_budget = {c["case"]: init(c)["b"] for c in study.cases()}
    for name in ["parent", "overlap", "retrieval", "agents", "group"]:
        timing = OUT / (
            "agents/clock.json"
            if name == "agents"
            else "comparators/" + name + "-clock.json"
        )
        if not timing.exists():
            continue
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
        calls = (
            (OUT / "agents").glob("*/calls/*.json")
            if name == "agents"
            else (OUT / "comparators/answers").glob("*.json")
            if name == "group"
            else []
        )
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
