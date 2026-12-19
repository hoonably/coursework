"""Replay smaller per-mutant budgets using the ordered schedules and observations from the 25% run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tarfile

from audit_filter_receipts import fingerprint, read_gzip
from filter_reference import CUT, neutral_order_ranges, sum_expected, uniform_expected


HERE = Path(__file__).resolve().parent
DATASET = HERE.parents[2] / "datasets/cohort-50"
RESULT = HERE / "budget-sensitivity.json"
BUDGETS = (5, 10, 25)
METHODS = ("kill_reach", "lexical", "qwen8_code", "hash_only")


def read_case(archive, case, name):
    return json.load(archive.extractfile(f'{case["path"]}/{name}.json'))


def case_inputs(case, archive):
    pre = read_case(archive, case, "initial/pre")
    eligible = {t for t, v in pre["original"].items() if v is not None}
    return eligible, read_case(archive, case, "labels")


def replay_case(case, frozen, published, eligible, labels, post):
    uid = case["post"]
    selected = frozen["chosen"]
    counts = {}
    for pct in BUDGETS:
        cap = (len(eligible) * pct + 99) // 100
        counts[pct] = {
            "scheduled_pairs": cap * len(selected),
            "selected_positives": sum(bool(labels[m]["witnesses"]) for m in selected),
            "uniform_expected": uniform_expected(labels, eligible, selected, cap),
            "methods": {arm: Counter() for arm in METHODS},
        }

    cut_diagnostic = {}
    for arm in METHODS:
        schedule = frozen["schedules"][arm]
        # The digests in the native results cover list order, including ties.
        if fingerprint(schedule) != published["schedule_sha256"][arm] or set(schedule) != set(selected):
            raise ValueError(f"Registered order or mutant set changed for {uid}/{arm}")
        native = frozen["observations"][arm]
        for mutant in selected:
            tests = schedule[mutant]
            if (len(tests) != (len(eligible) + 3) // 4 or len(set(tests)) != len(tests)
                    or not set(tests) <= eligible):
                raise ValueError(f"Invalid native quarter-budget schedule for {uid}/{arm}/{mutant}")
            witnesses = set(labels[mutant]["witnesses"])
            recorded = native["mutants"][mutant]["outcomes"]
            matched = {t for t in witnesses.intersection(tests)
                       if native["original"].get(t) == post["original"][t]
                       and recorded.get(t) == post["mutants"][mutant]["outcomes"][t]}
            if uid == CUT and witnesses and arm in ("qwen8_code", "hash_only"):
                ranks = [i for i, t in enumerate(tests, start=1) if t in matched]
                first_option = next((i for i, t in enumerate(tests, start=1)
                                     if "--complement" in t.split()[1:]), None)
                cut_diagnostic.setdefault(arm, {})[mutant] = {
                    "first_witness": min(ranks, default=None), "first_option": first_option}
            for pct in BUDGETS:
                cap = (len(eligible) * pct + 99) // 100
                prefix = tests[:cap]
                observed = len(matched.intersection(prefix))
                covered = len(witnesses.intersection(prefix))
                counts[pct]["methods"][arm].update(
                    confirmed=int(observed > 0), witness_pairs=observed,
                    reference_covered=int(covered > 0), reference_pairs=covered)
        full = counts[25]["methods"][arm]
        native_score = published["arms"][arm]
        if (full["confirmed"] != native_score["relevant_observed"]
                or full["witness_pairs"] != native_score["observed_witness_pairs"]
                or counts[25]["scheduled_pairs"] != native_score["scheduled"]
                or counts[25]["selected_positives"] != native_score["relevant_selected"]):
            raise ValueError(f"25% endpoint differs from native scores for {uid}/{arm}")
    return counts, cut_diagnostic


def summarize(rows):
    metrics = ("confirmed", "witness_pairs", "reference_covered", "reference_pairs")
    methods = {arm: {k: sum(row["methods"][arm][k] for row in rows) for k in metrics}
               for arm in METHODS}
    paired = Counter()
    for row in rows:
        if row["selected_positives"]:
            delta = row["methods"]["qwen8_code"]["confirmed"] - row["methods"]["hash_only"]["confirmed"]
            paired["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
    return {
        "commits": len(rows), "scheduled_pairs": sum(row["scheduled_pairs"] for row in rows),
        "selected_positives": sum(row["selected_positives"] for row in rows), "methods": methods,
        "uniform_expected": sum_expected(row["uniform_expected"] for row in rows),
        "qwen_vs_hash_positive_commits": {k: paired[k] for k in ("win", "tie", "loss")},
    }


def analyze():
    manifest = json.loads((DATASET / "manifest.json").read_bytes())
    frozen = read_gzip(HERE / "filter-receipts.json.gz")
    published = json.loads((HERE / "results.json").read_bytes())
    index = {r["uid"]: r for r in published["cases"]}
    if len(index) != 50 or set(frozen) != set(index) or set(index) != {c["post"] for c in manifest["cases"]}:
        raise ValueError("The registered inputs must describe the same 50 commits")
    archive_path = DATASET / manifest["archive"]["path"]
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["archive"]["sha256"]:
            raise ValueError("Cohort archive checksum mismatch")
    by_case = {}
    populations = []
    with tarfile.open(archive_path) as archive:
        for case in manifest["cases"]:
            uid = case["post"]
            eligible, labels = case_inputs(case, archive)
            witnesses = [labels[m]["witnesses"] for m in frozen[uid]["chosen"]
                         if labels[m]["relevant"] is True]
            if witnesses:
                populations.append((eligible, witnesses))
            post = read_case(archive, case, "initial/post")
            by_case[uid], diagnostic = replay_case(case, frozen[uid], index[uid], eligible, labels, post)
            if uid == CUT:
                cut_ranks = diagnostic

    budgets = []
    for pct in BUDGETS:
        rows = {uid: counts[pct] for uid, counts in by_case.items()}
        budgets.append({
            "percent": pct, "all": summarize(list(rows.values())),
            "coreutils_12": summarize([rows[CUT]]),
            "other_49": summarize([r for uid, r in rows.items() if uid != CUT]),
        })
    return {"budgets": budgets, "cut_first_test_ranks_among_selected_positives": cut_ranks,
            "neutral_order_sensitivity": neutral_order_ranges(populations, BUDGETS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the tracked summary")
    args = parser.parse_args()
    result = analyze()
    if args.write:
        RESULT.write_text(json.dumps(result, indent=2) + "\n")
    elif result != json.loads(RESULT.read_bytes()):
        raise SystemExit("Replay differs from the tracked summary")
    print("Budget   Pairs   Parent   Lexical   Qwen   Hash   Uniform expected")
    for row in result["budgets"]:
        overall = row["all"]
        values = [overall["methods"][m]["confirmed"] for m in METHODS]
        print(f"{row['percent']:>5}%  {overall['scheduled_pairs']:>6,}  {values[0]:>7}  "
              f"{values[1]:>8}  {values[2]:>5}  {values[3]:>5}  "
              f"{overall['uniform_expected']['relevant_covered']:>17.2f}")
