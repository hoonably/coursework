"""Score the recorded Sol group control against the 20-commit reference."""

import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from verify import references, score_filters, study

RESULTS = Path(__file__).resolve().parents[1] / "results"


def pairs(record):
    return {(m, t) for m, ts in record["tests"].items() for t in ts}


def summarize(rows):
    valid = [r for r in rows if r["w"]]
    return dict(
        mutants=sum(r["m"] for r in rows),
        witnesses=sum(r["hits"] for r in rows),
        recall=100 * mean(r["hits"] / r["w"] for r in valid),
    )


def score_group(root):
    times = study.read(root / "group-clock.json")
    rows = {}
    stats = Counter()
    for case in study.cases():
        _, raw, pre, post, labels = references(case)
        key = case["case"]
        record = study.read(root / key / "group.json")
        tests = {test for test, value in raw["original"].items() if value is not None}
        reference = {(mutant, test) for mutant, row in labels.items()
                     for test in row["witnesses"] if test in tests}
        scheduled = pairs(record)
        counts = score_filters(pre, post, record)
        assert len(scheduled) == counts["scheduled"] == min(20, len(labels)) * ((len(tests) + 3) // 4)
        hits = {(m, t) for m, t in scheduled & reference
                if record["original"].get(t) == post["original"][t]
                and record["mutants"][m]["outcomes"].get(t) == post["mutants"][m]["outcomes"][t]}
        assert len(hits) == counts["observed_witness_pairs"]
        found = sorted({m for m, _ in hits})
        builds = len(record["tests"])
        rows[key] = dict(m=len(found), found_ids=found, hits=len(hits), w=len(reference),
                         rounds=[[builds, len(scheduled), len(hits)]],
                         allocation=[[0, 0] for _ in range(3)], distinct=builds)
        stats.update({k: counts[k] for k in
                      ("scheduled", "returned", "rerun_comparable", "rerun_disagreements")})
        stats.update(cpu=record["wall_seconds"], builds=builds)
    assert len(rows) == 20 and stats["scheduled"] == 14038
    inference = sum(v for k, v in times.items() if k.startswith("infer"))
    return dict(summary=dict(**summarize(rows.values()), **stats, llm=inference,
                             total=stats["cpu"] + inference,
                             elapsed=sum(v for k, v in times.items() if k != "ordering")),
                rows=rows)


if __name__ == "__main__":
    with TemporaryDirectory() as scratch:
        with tarfile.open(RESULTS / "paper-runs.tar.gz") as bundle:
            bundle.extractall(scratch, filter="data")
        result = score_group(Path(scratch) / "comparators")
    assert result == study.read(RESULTS / "results.json")["group"], "Sol group replay mismatch"
    print("Verified Sol group scoring")
