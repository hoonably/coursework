"""Pool the two disjoint native studies and apply the registered extension decision."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
INITIAL = HERE.parent / "project-20/test-reserve"
MANIFEST = HERE.parents[2] / "datasets/cohort-50/manifest.json"
CUT = "7380cf792aa35b9328519c5f374036d5260704cb"


def read(path):
    return json.loads(path.read_bytes())


def counts(rows):
    # Only the two model-free reserve ablations use reference replay.
    totals = defaultdict(Counter)
    for row in rows:
        for arm, reference in row["arms"].items():
            if arm in {"reserve_hash", "reserve_parent"}:
                totals[arm].update(reference)
            else:
                totals[arm].update(row["native"][arm])
    return totals


def rate(row):
    return Fraction(row["bad_reuse"], row["known_skipped"])


def preserves_discoveries_and_gains_witnesses(totals):
    sol, lexical = totals["sol_only"], totals["lexical"]
    return (
        sol["relevant_observed"] >= lexical["relevant_observed"]
        and sol["observed_witness_pairs"] > lexical["observed_witness_pairs"]
    )


def summarize():
    manifest = read(MANIFEST)["cases"]
    before, extra = [read(folder / "results.json") for folder in (INITIAL, HERE)]
    phases = [before["cases"], extra["cases"]]
    ids = [{c["commit"] for c in rows} for rows in phases]
    if (
        list(map(len, phases)) != [20, 30]
        or ids[0] & ids[1]
        or ids[0] | ids[1] != {c["post"] for c in manifest}
    ):
        raise ValueError("Expected a disjoint partition of all published commits")
    all_cases = phases[0] + phases[1]
    full, new = counts(all_cases), counts(phases[1])
    for stats in full.values():
        if [stats[k] for k in ("scheduled", "possible", "relevant_selected", "witness_pairs")] != [
            32710,
            129838,
            31,
            906,
        ]:
            raise ValueError("Native cohort or budget is inconsistent")

    usage, grades = {}, {}
    bundles = []
    for folder in (INITIAL, HERE):
        with gzip.open(folder / "model-grades.json.gz", "rt") as stream:
            bundles.append(json.load(stream))
    for model in ("qwen8", "sol"):
        p, q = [res["registration"]["usage"][model] for res in (before, extra)]
        usage[model] = {
            k: p[k] + q[k]
            for k in ("input_tokens", "output_tokens", "requests", "seconds", "wall_span_seconds")
        }
        usage[model]["summed_native_seconds"] = sum(
            res["native_seconds"][model + "_only"] for res in (before, extra)
        )
        if bundles[0][model]["runtime"] != bundles[1][model]["runtime"]:
            raise ValueError(f"{model} runtime differs across phases")
        by_file = defaultdict(Counter)
        for bundle in bundles:
            for row in bundle[model]["rows"]:
                file_key, _ = row["key"].rsplit("-", 1)
                by_file[file_key].update(row["answer"]["grades"])
        histogram = sum(by_file.values(), Counter())
        grades[model] = dict(
            files=len(by_file),
            judgments=histogram.total(),
            histogram=histogram,
            constant_files=sum(len(v) == 1 for v in by_file.values()),
            minimum_distinct_grades=min(map(len, by_file.values())),
        )
    checks = {
        "additional_30_vs_grouped_overlap": preserves_discoveries_and_gains_witnesses(new),
        "additional_30_vs_hash_on_distinct": new["sol_only"]["relevant_observed"]
        >= new["hash_only"]["relevant_observed"],
        "all_50_vs_grouped_overlap": preserves_discoveries_and_gains_witnesses(full),
        "all_50_reuse_vs_grouped_overlap": rate(full["sol_only"]) <= rate(full["lexical"]),
    }
    wins = Counter()
    for row in all_cases:
        s, b = [row["native"][a] for a in ("sol_only", "lexical")]
        d = s["observed_witness_pairs"] - b["observed_witness_pairs"]
        wins[
            "win"
            if d > 0
            else "loss"
            if d < 0
            else "tie_with_witnesses"
            if s["witness_pairs"]
            else "no_witness_in_pool"
        ] += 1
    return dict(
        all=full,
        extension=new,
        without_cut=counts([r for r in all_cases if r["commit"] != CUT]),
        projects={
            project: counts([r for r in all_cases if r["project"] == project])
            for project in sorted({r["project"] for r in all_cases})
        },
        native_discrepancies=before["native_discrepancies"] + extra["native_discrepancies"],
        build_or_test_errors={
            arm: sum(r["mutant_build_or_test_errors"][arm] for r in (before, extra))
            for arm in before["mutant_build_or_test_errors"]
        },
        by_commit_vs_grouped_overlap=wins,
        usage=usage,
        grades=grades,
        promote_to_main=all(checks.values()),
        checks=checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    output = HERE / "combined.json"
    result = summarize()
    if args.verify:
        if read(output) != result:
            raise ValueError("Combined results differ from the published file")
    else:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("Promote to main:", result["promote_to_main"], result["checks"])
