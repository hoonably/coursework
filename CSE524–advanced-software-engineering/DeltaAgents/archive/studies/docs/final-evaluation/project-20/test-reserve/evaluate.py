"""Execute two frozen schedules and score all controls on identical test budgets."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

from study import EXTENSION, FIXED, REPORT, MODELS, WORK, cases, digest

# The import above initializes the experiment module paths.
# isort: split
from audit_filter_receipts import compact_observation, read_gzip, save_bundle
from blind_order import ordered_tests
from cohort_data import read, save
from filter_reference import CUT
from filtering import execute
from publish import score_filters
from run_lexical_filter import identifiers
from run_proposal_50 import JDK, references, repo_for

FIELDS = (
    "relevant_observed",
    "relevant_selected",
    "observed_witness_pairs",
    "witness_pairs",
    "bad_reuse",
    "known_skipped",
    "scheduled",
    "possible",
)


def registered():
    schedules = read(WORK / "schedules.json")
    registration = read(WORK / "registration.json")
    if digest(schedules) != registration["schedules_sha256"]:
        raise ValueError("Schedule differs from registration")
    return schedules, registration


def individual_control():
    # Post-hoc input-matched lexical control, committed to a schedule before native execution.
    inputs = read(WORK / "inputs.json")
    scores = {}
    for line in (WORK / "jobs.jsonl").read_text().splitlines():
        job = json.loads(line)
        uid = job["key"].split("-")[0]
        file, tests = inputs[uid]["jobs"][job["key"]]
        packet = job["prompt"]
        # Preserve the archived control for exact historical replay. matched_controls.py
        # corrects its literal line separator and runs the published replacement natively.
        edits = "\\n".join(
            line[1:] for line in packet["patch"].splitlines() if line.startswith(("+", "-"))
        )
        terms = identifiers(edits)
        out = scores.setdefault((uid, file), {})
        for test, desc in zip(tests, packet["tests"], strict=True):
            text = " ".join(" ".join(v) if isinstance(v, list) else v for v in desc.values())
            out[test] = len(terms & identifiers(text))
    plans = {}
    for uid, info in inputs.items():
        plans[uid] = {}
        for mutant, file in info["selected"].items():
            values = scores[uid, file]
            if set(values) != set(info["tests"]):
                raise ValueError("Incomplete lexical scores")
            plans[uid][mutant] = ordered_tests(info["tests"], values)[: len(info["lexical"][mutant])]
    lock = WORK / "individual-lock.json"
    sha = digest(plans)
    if lock.exists() and read(lock)["sha256"] != sha:
        raise ValueError("Individual lexical schedule changed")
    save(lock, {"sha256": sha})
    return plans


def run_one(job):
    case, policies, folder = job
    uid = case["post"]
    out = WORK / folder / (uid + ".json")
    if out.is_file():
        if {arm: row["tests"] for arm, row in read(out).items()} != policies:
            raise ValueError("Cached native schedule differs")
        return
    plan = read(Path(case["path"]) / "plan.json")
    runs = execute(plan, repo_for(case), policies)
    save(out, runs)
    print(case["project"], case["case"], "complete", flush=True)


def native(workers, mode):
    os.environ.setdefault("JAVA_HOME", str(JDK))
    schedules, _ = registered()
    folder = "native" if mode == "reserve" else "native-direct"
    arms = [f"{m}_{mode}" for m in MODELS]
    if mode == "individual":
        controls = individual_control()
        jobs = [(c, {"individual_lexical": controls[c["post"]]}, "native-individual") for c in cases()]
    else:
        jobs = [(c, {arm: schedules[c["post"]][arm] for arm in arms}, folder) for c in cases()]
    start = monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_one, jobs))
    print("Native pass wall seconds", round(monotonic() - start, 2), flush=True)


def score_case(pre, post, schedule, observed=None):
    # For replay each scheduled observation comes from the stable reference.
    # Unknowns remain unknown, exactly as in the native scorer.
    if observed is None:
        observed = {
            "original": post["original"],
            "mutants": {
                m: {"outcomes": {t: post["mutants"][m]["outcomes"].get(t) for t in tests}}
                for m, tests in schedule.items()
            },
        }
    if set(observed["mutants"]) != set(schedule):
        raise ValueError("Missing mutant execution record")
    counts = score_filters(pre, post, dict(tests=schedule, **observed))
    return {field: counts[field] for field in FIELDS}


def aggregate(rows):
    return {
        arm: {field: sum(row["arms"][arm][field] for row in rows) for field in FIELDS}
        for arm in rows[0]["arms"]
    }


def score(include_native, verify=False):
    schedules, reg = registered()
    individual = individual_control()
    historical = read_gzip(FIXED / "filter-receipts.json.gz")
    evidence = read_gzip(REPORT / "native.json.gz") if verify else {}
    rows, discrepancies = [], []
    for c in cases():
        uid = c["post"]
        _, _, pre, post, _ = references(c)
        old = historical[uid]
        arms = dict(old["schedules"])  # merge after validating the two reconstructed controls
        proposed = schedules[uid]
        for arm in ("hash_only", "lexical"):
            if proposed[arm] != arms[arm]:
                raise ValueError("Historical schedule mismatch: " + arm)
        arms.update(proposed)
        arms["individual_lexical"] = individual[uid]
        scores = {a: score_case(pre, post, schedule) for a, schedule in arms.items()}
        old_native = {
            a: score_case(pre, post, schedule, old["observations"][a])
            for a, schedule in old["schedules"].items()
        }
        for arm, counts in old_native.items():
            if any(v != old["arms"][arm][k] for k, v in counts.items()):
                raise ValueError("Original native totals did not reproduce")
        native_scores = dict(old_native)
        if include_native:
            if not verify:
                runs = {}
                for folder in ("native", "native-direct", "native-individual"):
                    runs.update(read(WORK / folder / (uid + ".json")))
                evidence[uid] = {}
                for arm, run in runs.items():
                    errors = {m: row["error"] for m, row in run["mutants"].items() if "error" in row}
                    evidence[uid][arm] = {
                        "observations": compact_observation(run),
                        "errors": errors,
                        "seconds": run["wall_seconds"],
                        "schedule_sha256": digest(run["tests"]),
                    }
            expected = {m + suffix for m in MODELS for suffix in ("_only", "_reserve")} | {
                "individual_lexical"
            }
            if set(evidence[uid]) != expected:
                raise ValueError("Incomplete fresh native conditions")
            for arm, receipt in evidence[uid].items():
                if receipt["schedule_sha256"] != digest(arms[arm]):
                    raise ValueError("Measured schedule changed")
                native_scores[arm] = score_case(pre, post, arms[arm], receipt["observations"])
        for arm, observed in native_scores.items():
            diff = {k: [scores[arm][k], v] for k, v in observed.items() if scores[arm][k] != v}
            if diff:
                discrepancies.append({"commit": uid, "arm": arm, "reference_vs_native": diff})
        if any(set(s) != set(old["chosen"]) for s in arms.values()):
            raise ValueError("Candidates differ across arms")
        for field in ("scheduled", "possible", "witness_pairs", "relevant_selected"):
            if len({s[field] for s in scores.values()}) != 1:
                raise ValueError("Noncomparable totals: " + field)
        rows.append(
            {
                "commit": uid,
                "case": c["case"],
                "project": c["project"],
                "arms": scores,
                "native": native_scores,
            }
        )
    pooled = aggregate(rows)
    count, totals = {
        "project-20": (20, [14038, 55815, 886, 28]),
        "extension-30": (30, [18672, 74023, 20, 3]),
    }[EXTENSION]
    if len(rows) != count or any(
        [s["scheduled"], s["possible"], s["witness_pairs"], s["relevant_selected"]]
        != totals
        for s in pooled.values()
    ):
        raise ValueError("Unexpected project cohort or reference denominator")
    result = {
        "registration": reg,
        "individual_schedule_sha256": digest(individual),
        "all": pooled,
        "without_cut": aggregate([r for r in rows if r["commit"] != CUT]),
        "projects": {
            p: aggregate([r for r in rows if r["project"] == p])
            for p in sorted({r["project"] for r in rows})
        },
        "native_all": aggregate([{"arms": r["native"]} for r in rows]),
        "native_discrepancies": discrepancies,
        "cases": rows,
    }
    if include_native:
        result["native_seconds"] = {
            a: sum(ev[a]["seconds"] for ev in evidence.values()) for a in evidence[rows[0]["commit"]]
        }
        result["mutant_build_or_test_errors"] = {
            a: sum(len(ev[a]["errors"]) for ev in evidence.values()) for a in evidence[rows[0]["commit"]]
        }
        if verify:
            if result != read(REPORT / "results.json"):
                raise ValueError("Recomputed results differ from the published counts")
            print("Verified both model receipts, schedules, native outcomes and all tables.")
        else:
            save_bundle(REPORT / "native.json.gz", evidence)
            save(REPORT / "results.json", result)
    else:
        save(WORK / "replay.json", result)
    for arm, r in pooled.items():
        other = result["without_cut"][arm]
        print(
            arm,
            r["relevant_observed"],
            r["observed_witness_pairs"],
            r["bad_reuse"],
            r["known_skipped"],
            "without Coreutils 12:",
            other["relevant_observed"],
            other["observed_witness_pairs"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["replay", "native", "native-direct", "native-individual", "report", "verify"]
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage.startswith("native"):
        native(
            args.workers,
            {"native": "reserve", "native-direct": "only", "native-individual": "individual"}[
                args.stage
            ],
        )
    else:
        score(args.stage in {"report", "verify"}, verify=args.stage == "verify")
