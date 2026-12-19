"""Predict skipped kill-matrix cells after executing the fixed quarter-budget schedule."""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "reproduction/main/project-20/test-reserve"
sys.path.insert(0, str(STUDY))
import study
from group_baseline import references


def kill(run, mutant, test):
    original = run["original"].get(test)
    output = run["mutants"][mutant]["outcomes"].get(test)
    return None if original is None or output is None else output != original


def predict(parent, schedule, executed):
    """Only parent evidence and observations of scheduled executions are available here."""
    tests = sorted(t for t, v in parent["original"].items() if v is not None)
    predictions = {}
    for test in tests:
        family = test.split("#")[0] if "#" in test else test.split("/")[0]
        signature = tuple(kill(parent, m, test) for m in sorted(schedule))
        predictions[test] = (family, signature)
    output = {}
    for mutant, selected in schedule.items():
        selected = set(selected)
        records = executed["mutants"][mutant]["outcomes"]
        assert records.keys() <= selected
        votes = defaultdict(list)
        for t in selected:
            value = kill(executed, mutant, t)
            if value is not None:
                votes[predictions[t]].append(value)
        for t in set(tests) - selected:
            old = kill(parent, mutant, t)
            group = votes[predictions[t]]
            unanimous = len(group) >= 2 and len(set(group)) == 1
            output[mutant,t] = (old, group[0] if unanimous else old)
    return output


def main():
    native = json.loads(gzip.decompress((STUDY / "native.json.gz").read_bytes()))
    controls = json.loads((STUDY / "results.json").read_bytes())["cases"]
    schedules = json.loads((study.WORK / "schedules.json").read_bytes())
    scores = {}
    for c in study.cases():
        uid = c["post"]
        _, _, parent, truth, _ = references(c)
        scores[uid] = {}
        for arm in ("sol_only", "qwen8_only"):
            selected = schedules[uid][arm]
            run = native[uid][arm]
            assert study.digest(selected) == run["schedule_sha256"]
            frozen = predict(parent, selected, run["observations"])
            counts = Counter(scheduled=sum(map(len,selected.values())), skipped=len(frozen))
            for (m,t),(old,new) in frozen.items():
                answer = kill(truth,m,t)
                if None in (old,answer):
                    continue
                counts["scored"] += 1
                counts["reuse_errors"] += old != answer
                counts["prediction_errors"] += new != answer
                counts["corrected"] += old != answer and new == answer
                counts["introduced"] += old == answer and new != answer
                counts["false_kills"] += new and not answer
                counts["missed_kills"] += answer and not new
            published = next(row for row in controls if row["commit"] == uid)["native"][arm]
            assert (counts["scored"],counts["reuse_errors"]) == (published["known_skipped"],published["bad_reuse"])
            scores[uid][arm] = counts
    totals = {}
    for arm in ("sol_only","qwen8_only"):
        rows = [v[arm] for v in scores.values()]
        total = Counter()
        for row in rows:
            total.update(row)
        assert len(rows)==20 and total["scheduled"]==14038 and total["skipped"]==41777
        total["commits_improved"] = sum(r["corrected"]>r["introduced"] for r in rows)
        total["commits_worse"] = sum(r["corrected"]<r["introduced"] for r in rows)
        totals[arm] = total
    (HERE / "results.json").write_text(json.dumps(dict(totals=totals,commits=scores),indent=2,sort_keys=True)+"\n")
    print(json.dumps(totals,indent=2))


if __name__ == "__main__":
    main()
