"""Package or verify the 50-commit fixed-mutant native test-filter receipts.

From the mutant-gdm root, 'python3 .../audit_filter_receipts.py verify' needs
only Python and the tracked cohort archive. It makes no LLM or native calls.
"""
import argparse
import gzip
import hashlib
import json
from math import ceil, isclose
from statistics import median
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path.cwd() / "src/history_selection"))
from cohort import load
from consensus import agree, parent_reference
from publish import score_filters
from selection import history_vectors
from filter_reference import CUT, sum_expected, uniform_expected


DIRECTORY = Path(__file__).resolve().parent


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_bundle(path, data):
    # Deterministic, atomic gzip export so a failed pack cannot corrupt the bundle.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "bundle.gz"
        with temporary.open("wb") as file:
            with gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as compressed:
                compressed.write(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        temporary.replace(path)


def compact_observation(native):
    return {"original": native["original"],
            "mutants": {m: {"outcomes": row["outcomes"]} for m, row in native["mutants"].items()}}


def attach_run(source, campaign, output):
    frozen = read_gzip(source)
    registration = load(campaign / "registration.json")
    arm = registration["arm"]
    if set(registration["schedules"]) != set(frozen):
        raise ValueError("Native registration and frozen cohort do not match")
    if registration["workers"] < 1:
        raise ValueError("Invalid registered concurrency")
    for uid, case in frozen.items():
        native = load(campaign / "native" / f"{uid}.json")
        choice = load(campaign / "decisions" / f"{uid}.json")
        completed = load(campaign / "completed" / f"{uid}.json")
        if (native["tests"] != choice["schedule"] or
                choice["selected"] != case["chosen"] or
                fingerprint(native["tests"]) != registration["schedules"][uid]):
            raise ValueError(f"Native receipt differs from the registered {arm} schedule for {uid}")
        case["schedules"][arm] = native["tests"]
        case["observations"][arm] = compact_observation(native)
        case["arms"] = completed["arms"]
        case.setdefault("native_run", {})[arm] = {
            "filter_wall_seconds": choice["filter_wall_seconds"],
            "native_wall_seconds": native["wall_seconds"],
            "setup_seconds": native["setup_seconds"],
            "workers": registration["workers"],
            "test_outcome_errors": {m: row["error"] for m, row in native["mutants"].items() if "error" in row},
        }
    save_bundle(output, frozen)


def fingerprint(item):
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def pack(fixed_file, old, new, output):
    frozen = read_gzip(fixed_file)
    for uid, case in frozen.items():
        arms = load(old / "native" / f"{uid}.json")
        arms["lexical"] = load(new / "native" / f"{uid}.json")
        case["arms"]["lexical"] = load(new / "completed" / f"{uid}.json")["arms"]["lexical"]
        case["schedules"]["lexical"] = arms["lexical"]["tests"]
        case["observations"] = {}
        for name, arm in arms.items():
            if arm["tests"] != case["schedules"][name]:
                raise ValueError(f"Original native receipt has a different schedule in {uid}/{name}")
            # Retain every actual observation, including unknowns. The
            # per-test output fingerprint is what the original scorer compared.
            case["observations"][name] = compact_observation(arm)
    save_bundle(output, frozen)


def verify(bundle, result):
    dataset = Path("datasets/cohort-50")
    manifest = load(dataset / "manifest.json")
    archive = dataset / manifest["archive"]["path"]
    with archive.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != manifest["archive"]["sha256"]:
            raise ValueError("Unexpected cohort archive checksum")
    frozen = read_gzip(bundle)
    rows = {row["uid"]: row for row in result["cases"]}
    uids = {c["post"] for c in manifest["cases"]}
    if len(uids) != 50 or len(result["cases"]) != 50 or set(rows) != uids or set(frozen) != uids:
        raise ValueError("The three input files must describe the same 50 commits")
    arms = {"kill_reach", "lexical", "hash_only", "qwen8_code"}
    found = {arm: set() for arm in arms}
    scheduled_witnesses = {arm: set() for arm in arms}
    expected = {}
    hashes = {arm: {} for arm in arms}
    native_counts = {}
    with TemporaryDirectory() as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        for case in manifest["cases"]:
            uid = case["post"]
            data = frozen[uid]
            directory = Path(tmp) / case["path"]
            init, repeat = directory / "initial", directory / "repeat"
            raw = load(init / "pre.json")
            p1, _ = parent_reference(init, raw)
            p2, _ = parent_reference(repeat, load(repeat / "pre.json"))
            pre, _ = agree(p1, p2, "pre")
            post, _ = agree(load(init / "post.json"), load(repeat / "post.json"), "post")
            vectors = history_vectors(raw)
            eligible = {test for test, result in raw["original"].items() if result is not None}
            order = sorted(load(directory / "plan.json")["candidates"],
                           key=lambda r: (-len(vectors[r["id"]]["killed"]), r["distance"], r["id"]))
            if [r["id"] for r in order[:20]] != data["chosen"]:
                raise ValueError(f"Frozen selection differs from the parent ranking for {uid}")
            if set(data["schedules"]) != arms or set(data["observations"]) != arms or set(rows[uid]["arms"]) != arms:
                raise ValueError(f"Missing native arm in {uid}")
            # Independent reconstruction of the original Qwen tie break.
            def hash_key(test):
                return hashlib.sha256(("sol-semantic-blind-v1filter/" + test).encode()).hexdigest()
            hash_order = sorted(eligible, key=hash_key)[:ceil(len(eligible) / 4)]
            truth = load(directory / "labels.json")
            expected[uid] = uniform_expected(truth, eligible, data["chosen"])
            if expected[uid] != rows[uid]["uniform_expected"]:
                raise ValueError(f"Uniform expectation mismatch in {uid}")
            native_counts[uid] = {}
            for arm, tests in data["schedules"].items():
                hashes[arm][uid] = fingerprint(tests)
                observation = data["observations"][arm]
                if set(tests) != set(data["chosen"]) or set(observation["mutants"]) != set(tests):
                    raise ValueError(f"Mutant selection differs for {uid}/{arm}")
                for mutant, chosen in tests.items():
                    if len(chosen) != ceil(len(eligible) / 4) or len(chosen) != len(set(chosen)) or set(chosen) - eligible:
                        raise ValueError(f"Wrong budget or unknown test for {uid}/{arm}")
                    if arm == "hash_only" and chosen != hash_order:
                        raise ValueError(f"Hash order differs for {uid}/{mutant}")
                    if set(chosen).intersection(truth[mutant]["witnesses"]):
                        scheduled_witnesses[arm].add((uid, mutant))
                actual = score_filters(pre, post, dict(observation, tests=tests))
                native_counts[uid][arm] = actual
                for m, observation_for_mutant in observation["mutants"].items():
                    single = {"original": observation["original"], "mutants": {m: observation_for_mutant},
                              "tests": {m: tests[m]}}
                    if score_filters(pre, post, single)["relevant_observed"]:
                        found.setdefault(arm, set()).add((uid, m))
                for field, value in actual.items():
                    if rows[uid]["arms"][arm][field] != value:
                        raise ValueError(f"Case score mismatch: {uid}/{arm}/{field}")
                timing = rows[uid]["arms"][arm]
                archived = data["arms"][arm]
                if any(timing[field] != archived[field] for field in timing):
                    raise ValueError(f"Published timing or score differs from receipt in {uid}/{arm}")
                if arm == "hash_only":
                    recorded = data["native_run"][arm]
                    fields = ["filter_wall_seconds", "native_wall_seconds"]
                    total_seconds = data["ranking_seconds"] + sum(recorded[k] for k in fields)
                    if (any(timing[k] != recorded[k] for k in fields) or
                            not isclose(total_seconds, timing["total_wall_seconds"]) or recorded["workers"] < 1):
                        raise ValueError(f"Hash timing mismatch in {uid}")
            if rows[uid]["decision_sha256"] != hashes["hash_only"][uid]:
                raise ValueError(f"Measured arm digest mismatch in {uid}")
            if rows[uid]["schedule_sha256"] != {arm: hashes[arm][uid] for arm in arms}:
                raise ValueError(f"Per-case schedule fingerprint mismatch in {uid}")
    if result["measured_arm"] != "hash_only" or len({c["native_run"]["hash_only"]["workers"] for c in frozen.values()}) != 1:
        raise ValueError("Inconsistent hash-run provenance")
    if result["schedules_sha256_by_arm"] != {arm: fingerprint(items) for arm, items in hashes.items()}:
        raise ValueError("Registered schedule fingerprint mismatch")
    projects = {c["project"] for c in manifest["cases"]}
    if set(result["projects"]) != projects:
        raise ValueError("Missing project")
    groups = [(result["all"], sorted(uids)), (result["leave_out_coreutils_12"], sorted(uids - {CUT}))]
    for project in projects:
        groups.append((result["projects"][project], [c["post"] for c in manifest["cases"] if c["project"] == project]))
    for summary, group in groups:
        if summary["commits"] != len(group) or summary["selected"] != sum(len(frozen[uid]["chosen"]) for uid in group):
            raise ValueError("Aggregate population mismatch")
        if summary["uniform_expected"] != sum_expected(expected[uid] for uid in group):
            raise ValueError("Aggregate uniform expectation mismatch")
        for pair, counts in summary["pairs"].items():
            left, right = pair.split("_vs_")
            differences = [native_counts[uid][left]["relevant_observed"] -
                           native_counts[uid][right]["relevant_observed"] for uid in group]
            expected_counts = {"win": sum(d > 0 for d in differences), "tie": differences.count(0),
                               "loss": sum(d < 0 for d in differences)}
            if counts != expected_counts:
                raise ValueError(f"Commitwise win/tie/loss mismatch for {pair}")
        for arm in arms:
            scores = [native_counts[uid][arm] for uid in group]
            published = summary["arms"][arm]
            if any(sum(row[k] for row in scores) != published[k] for k in scores[0]):
                raise ValueError(f"Aggregate score mismatch for {arm}")
            timings = [rows[uid]["arms"][arm] for uid in group]
            for field in ("filter_wall_seconds", "native_wall_seconds", "total_wall_seconds"):
                if not isclose(sum(r[field] for r in timings), published[field]):
                    raise ValueError(f"Aggregate timing mismatch for {arm}/{field}")
            if median(r["total_wall_seconds"] for r in timings) != published["total_median_seconds"]:
                raise ValueError(f"Aggregate median time mismatch for {arm}")
    for arm in sorted(arms):
        total = result["all"]["arms"][arm]
        if (total["relevant_selected"], total["scheduled"], total["possible"], result["all"]["selected"]) != (31, 32710, 129838, 828):
            raise ValueError(f"Shared cohort or budget mismatch for {arm}")
        print(f"{arm}: {total['relevant_observed']}/{total['relevant_selected']} confirmed; "
              f"{total['bad_reuse']}/{total['known_skipped']} wrong reuse; "
              f"{total['scheduled']}/{total['possible']} scheduled; "
              f"{len(scheduled_witnesses[arm])} covered in the frozen witness sets")
    print(f"Uniform expected reference discoveries: {result['all']['uniform_expected']['relevant_covered']:.6f}/31")
    hash_hits, qwen_hits = found["hash_only"], found["qwen8_code"]
    print(f"Native Qwen and fixed hash: both {len(hash_hits & qwen_hits)}, "
          f"Qwen only {len(qwen_hits - hash_hits)}, hash only {len(hash_hits - qwen_hits)}")
    lexical, qwen = found["lexical"], found["qwen8_code"]
    print(f"Confirmed mutant IDs: both {len(lexical & qwen)}, lexical only {len(lexical - qwen)}, "
          f"Qwen only {len(qwen - lexical)}, union {len(qwen | lexical)}")
    print("Verified every arm on every commit against replicated observations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    collect = sub.add_parser("pack", help="Collect native outcomes and schedules from original local runs")
    for option in ("fixed", "old", "new", "output"):
        collect.add_argument("--" + option, type=Path, required=True)
    extend = sub.add_parser("attach", help="Add one registered native campaign to a frozen receipt bundle")
    for option in ("fixed", "campaign", "output"):
        extend.add_argument("--" + option, type=Path, required=True)
    check = sub.add_parser("verify", help="Recompute each reported count from the saved observations")
    check.add_argument("--bundle", type=Path, default=DIRECTORY / "filter-receipts.json.gz")
    check.add_argument("--results", type=Path, default=DIRECTORY / "results.json")
    args = parser.parse_args()
    if args.mode == "pack":
        pack(args.fixed, args.old, args.new, args.output)
    elif args.mode == "attach":
        attach_run(args.fixed, args.campaign, args.output)
    else:
        verify(args.bundle, load(args.results))
