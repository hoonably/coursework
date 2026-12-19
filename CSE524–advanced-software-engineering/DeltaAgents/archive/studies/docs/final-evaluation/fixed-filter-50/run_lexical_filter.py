"""Evaluate lexical or fixed-hash test filtering using the frozen 50-commit parent-ranked cohort.

Run from the mutant-gdm repository root after preparing the native test environments.
The --fixed file stores original arm decisions and aggregate receipts, including
their original timing. It can be exported with the export subcommand.
"""
import argparse
from collections import Counter
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from itertools import combinations
from math import ceil
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import monotonic

sys.path.insert(0, str(Path.cwd() / "src/ours/qwen_sweep"))
from cohort_data import read, save
import run_proposal_50 as proposal
from acquire import WORK
from codex_blind import encode, key
from filtering import execute, test_context
from publish import score_filters
from selection import history_vectors
from filter_reference import CUT, sum_expected, uniform_expected


ARMS = ("kill_reach", "lexical", "hash_only", "qwen8_code")
TOKEN = re.compile(r"--?[A-Za-z][A-Za-z0-9_-]*|[A-Za-z_][A-Za-z0-9_]*")


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def identifiers(text):
    return {token.lstrip("-").replace("-", "_").casefold() for token in TOKEN.findall(text)}


def lexical_policy(plan, repo, tests, selected):
    """Use only patch text, test descriptions, and which source file is mutated."""
    patches = {}
    for patch in plan["diffs"]:
        # Qwen received the first 1,200 characters, including hunk headers.
        lines = patch["diff"][:1200].splitlines()
        edits = "\n".join(line[1:] for line in lines if line.startswith(("+", "-")))
        patches[patch["file"]] = identifiers(edits)
    groups = []
    for family, members, example in test_context(plan, repo, tests):
        names = [name.rsplit("#", 1)[-1] for name in members]
        texts = [family, *names]
        if isinstance(example, str):
            texts.append(example)
        else:
            for item in example:
                texts.extend([*item["argv"], item["stdin"]])
        groups.append((members, identifiers("\n".join(texts))))
    budget = ceil(len(tests) / 4)
    ordering = {}
    for filename, tokens in patches.items():
        scores = {test: len(words & tokens) for members, words in groups for test in members}
        ordering[filename] = sorted(tests, key=lambda t: (-scores[t], key("filter/" + t)))[:budget]
    files = {row["id"]: row["file"] for row in plan["candidates"]}
    return {mutant: ordering[files[mutant]] for mutant in selected}


def export_fixed(path, original):
    records = {}
    for case in proposal.population():
        uid = case["post"]
        data = read(original / "decisions" / f"{uid}.json")
        done = read(original / "completed" / f"{uid}.json")
        records[uid] = {
            "chosen": data["chosen"], "parent_sha": data["parent_sha"],
            "ranking_seconds": data["ranking_seconds"], "schedules": data["arms"],
            "arms": done["arms"], "usage": done["usage"],
        }
    with gzip.open(path, "wt", encoding="utf-8") as out:
        json.dump(records, out, sort_keys=True, separators=(",", ":"))


def register(case, historical, out, arm):
    path = Path(case["path"])
    plan = read(path / "plan.json")
    if case.get("portable") or case["project"] == proposal.CLI:
        raw = read(path / "initial/pre.json")
    else:
        raw = read(WORK / case["project"] / case["post"][:12] / "pre.json")
    # The verified portable archive omits timings and build metadata present
    # in the original full-file hash. Both layouts must reproduce the same
    # ranked IDs and eligible test budgets below.
    if not case.get("portable") and digest(raw) != historical["parent_sha"]:
        raise ValueError(f"Parent observations differ for {case['post']}")
    vectors = history_vectors(raw)
    order = sorted(plan["candidates"], key=lambda r: (-len(vectors[r["id"]]["killed"]), r["distance"], r["id"]))
    chosen = [row["id"] for row in order[:proposal.CAP]]
    if chosen != historical["chosen"]:
        raise ValueError(f"Ranked mutant set differs for {case['post']}")
    tests = sorted(t for t, value in raw["original"].items() if value is not None)
    started = monotonic()
    if arm == "hash_only":
        # These are exactly the existing tie-break scores, with no policy grades.
        order = sorted(tests, key=lambda t: key("filter/" + t))[:ceil(len(tests) / 4)]
        schedule = dict.fromkeys(chosen, order)
    else:
        schedule = lexical_policy(plan, proposal.repo_for(case), tests, chosen)
    duration = monotonic() - started
    if arm in historical["schedules"] and historical["schedules"][arm] != schedule:
        raise ValueError(f"Recomputed {arm} schedule differs for {case['post']}")
    for policy in [schedule, *historical["schedules"].values()]:
        if set(policy) != set(chosen):
            raise ValueError("Candidate coverage differs across arms")
        for values in policy.values():
            if len(values) != ceil(len(tests) / 4) or len(set(values)) != len(values) or set(values) - set(tests):
                raise ValueError("Per-mutant budget or eligible test set differs")
    decision = {"arm": arm, "schedule": schedule, "selected": chosen, "filter_wall_seconds": duration}
    uid = case["post"]
    path = out / "decisions" / f"{uid}.json"
    if path.is_file():
        cached = read(path)
        if cached.get("arm", "lexical") != arm or cached["schedule"] != schedule or cached["selected"] != chosen:
            raise ValueError(f"Previous filter decision differs in {uid}; use a fresh output directory")
    else:
        save(path, decision)
    return digest(schedule)


def measure(case, historical, out, arm):
    uid = case["post"]
    decision = read(out / "decisions" / f"{uid}.json")
    target = out / "completed" / f"{uid}.json"
    registration_sha = digest(decision["schedule"])
    if target.is_file() and read(target)["decision_sha256"] != registration_sha:
        raise ValueError("Native results do not match registered decisions")
    plan, raw, pre, post, truth = proposal.references(case)
    # JSON storage sorts keys. Restore the original mutation order before execution.
    policy = {m: decision["schedule"][m] for m in decision["selected"]}
    native_file = out / "native" / f"{uid}.json"
    if native_file.is_file():
        native = read(native_file)
        if native["tests"] != policy:
            raise ValueError(f"Native rerun schedule mismatch in {uid}")
    else:
        native = execute(plan, proposal.repo_for(case), {arm: policy})[arm]
        save(native_file, native)
    scores = score_filters(pre, post, native)
    scores["filter_wall_seconds"] = decision["filter_wall_seconds"]
    scores["native_wall_seconds"] = native["wall_seconds"]
    scores["total_wall_seconds"] = historical["ranking_seconds"] + scores["filter_wall_seconds"] + native["wall_seconds"]
    arms = {**historical["arms"], arm: scores}
    for field in ("scheduled", "possible", "relevant_selected", "reference_pairs", "witness_pairs"):
        if len({arm[field] for arm in arms.values()}) != 1:
            raise ValueError(f"Reference or budget mismatch: {uid}/{field}")
    row = {
        "uid": uid, "project": case["project"], "case": case["case"], "chosen": len(policy),
        "official_positives": sum(v["relevant"] is True for v in truth.values()),
        "qwen_usage": historical["usage"], "decision_sha256": registration_sha, "arms": arms,
        "native_errors": sum("error" in record for record in native["mutants"].values()),
    }
    eligible = {test for test, value in raw["original"].items() if value is not None}
    row["uniform_expected"] = uniform_expected(truth, eligible, policy)
    row["schedule_sha256"] = {name: digest(tests) for name, tests in
                              {**historical["schedules"], arm: policy}.items()}
    # Inspect the previously identified case only after freezing all decisions.
    if uid == CUT:
        relevant = [m for m in policy if truth[m]["relevant"] is True]
        schedules = {**historical["schedules"], arm: policy}
        row["complement_assigned_among_selected_positives"] = {
            name: sum("--complement" in t.split()[1:] for m in relevant for t in schedule[m])
            for name, schedule in schedules.items()
        }
    save(target, row)
    print(f"Completed {case['project']} {case['case']}: {scores['relevant_observed']}/{scores['relevant_selected']}", flush=True)
    return row


def summarize(rows):
    arms = {}
    available = [name for name in ARMS if name in rows[0]["arms"]]
    for name in available:
        data = [r["arms"][name] for r in rows]
        totals = {k: sum(a[k] for a in data) for k in data[0]}
        totals["total_median_seconds"] = median(a["total_wall_seconds"] for a in data)
        arms[name] = totals
    pairs = {}
    pair_order = [name for name in ("lexical", "qwen8_code", "hash_only", "kill_reach") if name in arms]
    for left, right in combinations(pair_order, 2):
        results = Counter()
        for row in rows:
            diff = row["arms"][left]["relevant_observed"] - row["arms"][right]["relevant_observed"]
            results["win" if diff > 0 else "loss" if diff < 0 else "tie"] += 1
        pairs[f"{left}_vs_{right}"] = {k: results[k] for k in ("win", "tie", "loss")}
    return {"commits": len(rows), "selected": sum(row["chosen"] for row in rows),
            "uniform_expected": sum_expected(row["uniform_expected"] for row in rows),
            "pairs": pairs, "arms": arms, "qwen_usage": proposal.add_usage(r["qwen_usage"] for r in rows)}


def run(fixed, out, workers, arm):
    if (proposal.JDK / "bin/java").is_file():
        os.environ.setdefault("JAVA_HOME", str(proposal.JDK))
    with gzip.open(fixed, "rt") as file:
        historical = json.load(file)
    cases = proposal.population()
    if set(historical) != {c["post"] for c in cases} or len(cases) != 50:
        raise ValueError("Frozen cohort mismatch")
    hashes = {c["post"]: register(c, historical[c["post"]], out, arm) for c in cases}
    registration = out / "registration.json"
    if registration.exists():
        prior = read(registration)
        if prior.get("arm", "lexical") != arm or prior["schedules"] != hashes:
            raise ValueError("Output already contains another experiment's registration")
    else:
        save(registration, {"arm": arm, "workers": workers,
                            "rule_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            "schedules": hashes, "schedules_sha256": digest(hashes)})
    print(f"Registered {len(hashes)} schedules: {digest(hashes)}", flush=True)
    # Interleave projects; each worker builds its own private C/Java test tree.
    projects = sorted({c["project"] for c in cases})
    groups = [[c for c in cases if c["project"] == project] for project in projects]
    interleaved = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda c: measure(c, historical[c["post"]], out, arm), interleaved))
    schedule_digests = {name: digest({row["uid"]: row["schedule_sha256"][name] for row in rows})
                        for name in rows[0]["schedule_sha256"]}
    result = {"all": summarize(rows), "projects": {p: summarize([r for r in rows if r["project"] == p]) for p in projects},
              "leave_out_coreutils_12": summarize([r for r in rows if r["uid"] != CUT]),
              "cases": rows, "measured_arm": arm, "schedules_sha256_by_arm": schedule_digests}
    scores = result["all"]["arms"][arm]
    if (len(rows), result["all"]["selected"], scores["scheduled"], scores["possible"], scores["relevant_selected"]) != (50, 828, 32710, 129838, 31):
        raise ValueError("Fixed 50-commit budget mismatch")
    save(out / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("export", help="Export reference Qwen/parent choices from prior campaign")
    export.add_argument("--original", type=Path, required=True)
    export.add_argument("--fixed", type=Path, required=True)
    evaluate = modes.add_parser("run", help="Freeze decisions, run the selected arm, and aggregate against archived comparators")
    evaluate.add_argument("--fixed", type=Path, required=True)
    evaluate.add_argument("--arm", choices=["lexical", "hash_only"], default="lexical")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.mode == "export":
        export_fixed(args.fixed, args.original)
    else:
        run(args.fixed, args.output, args.workers, args.arm)
