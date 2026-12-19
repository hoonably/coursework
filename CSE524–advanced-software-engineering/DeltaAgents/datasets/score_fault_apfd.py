#!/usr/bin/env python3
"""Replay fault revelation for the frozen 50-commit ranking and test observations."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean, median
import tarfile

DATA = Path(__file__).resolve().parent / "cohort-50"
DEFAULT_METHODS = ("random", "distance", "static_xgb", "static/full/all", "ensemble",
                   "qwen8", "qwen_xgb", "sol_xgb", "sol", "proposal/qwen8/rolling",
                   "proposal/sol/rolling")


def checked_sha256(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum differs for {path.name}")


def load_inputs(data):
    manifest = json.loads((data / "manifest.json").read_bytes())
    spec = json.loads((data / "fault-apfd.json").read_bytes())
    evidence = data / spec["archive"]["path"]
    observations = data / manifest["archive"]["path"]
    checked_sha256(evidence, spec["archive"]["sha256"])
    checked_sha256(observations, manifest["archive"]["sha256"])
    with gzip.open(evidence, "rt", encoding="utf-8") as stream:
        packed = json.load(stream)
    if packed["observation_sha256"] != manifest["archive"]["sha256"]:
        raise ValueError("Evidence was acquired on a different frozen cohort")
    if {case["post"] for case in manifest["cases"]} != set(packed["cases"]):
        raise ValueError("Fault evidence must account for every frozen commit")
    return manifest["cases"], observations, packed


def draws_for(case, seed, budget):
    rng = Random(seed + 1000 * int(case[:8], 16))
    return [(rng.random(), rng.random()) for _ in range(budget)]


def detection_rank(order, ordinary, trigger_counts, draws):
    chosen = set()
    consumed = 0
    for mutant in order:
        kills = ordinary[mutant]
        if not chosen.isdisjoint(kills):
            continue
        chance, choice = draws[consumed]
        consumed += 1
        triggers = trigger_counts[mutant]
        if triggers and chance * (len(kills) + triggers) < triggers:
            return consumed
        if kills:
            chosen.add(kills[int(choice * len(kills))])
        if consumed == len(draws):
            break
    return len(draws) + 1


def archive_json(archive, relative):
    with archive.extractfile(relative) as stream:
        return json.load(stream)


def stable_observations(archive, path, ids, triggers):
    first, second = (archive_json(archive, f"{path}/{phase}/post.json")
                     for phase in ("initial", "repeat"))
    original = {test: value for test, value in first["original"].items()
                if value is not None and second["original"].get(test) == value and test not in triggers}
    for key in ids:
        a, b = (run["mutants"][key]["outcomes"] for run in (first, second))
        yield tuple(sorted(test for test in a.keys() & original.keys()
                           if a[test] is not None and a[test] == b.get(test) and a[test] != original[test]))


def custom_orders(path):
    cases = json.loads(path.read_bytes())["cases"]
    orders = {case["id"]: case["ranking"] for case in cases}
    if len(orders) != len(cases):
        raise ValueError("Repeated commit ID in custom rankings")
    return orders


def audit_orders(name, orders, sizes, *, ids_by_commit=None):
    if set(orders) != sizes.keys():
        raise ValueError(f"{name}: ranking must cover all 50 commits")
    for commit, order in orders.items():
        base = range(sizes[commit]) if ids_by_commit is None else ids_by_commit[commit]
        if len(order) != sizes[commit] or set(order) != set(base):
            raise ValueError(f"{name}: incorrect candidate IDs in {commit}")


def aggregate(items, budget):
    if not items:
        return None
    low = [rank for a, _ in items for rank in a]
    high = [rank for _, b in items for rank in b]

    def apfd(ranks):
        return (budget + 1 - median(ranks)) / budget

    return {"median_apfd": [apfd(low), apfd(high)],
            "detection_rate_at_budget": [mean(r <= budget for r in values) for values in (low, high)]}


def score(directory, methods, rankings, budget, repeats, *, commits=None):
    cases, observations, evidence = load_inputs(directory)
    sizes = {case["post"]: case["size"] for case in cases}
    all_orders = evidence["orders"]
    if methods == ["all"]:
        methods = ["random", *all_orders]
    elif not methods:
        methods = list(DEFAULT_METHODS)
    missing = set(methods) - all_orders.keys() - {"random"}
    if missing:
        raise ValueError(f"Unknown saved methods: {', '.join(sorted(missing))}")
    selected = {name: all_orders[name] for name in dict.fromkeys(methods) if name != "random"}
    if rankings:
        ids_by_commit = {u: value["candidate_ids"] for u, value in evidence["cases"].items()}
        if "custom_xgboost" in selected:
            raise ValueError("The name custom_xgboost is reserved")
        ids = custom_orders(rankings)
        audit_orders("custom XGBoost", ids, sizes, ids_by_commit=ids_by_commit)
        custom = {}
        for uid, source in ids_by_commit.items():
            positions = {key: i for i, key in enumerate(source)}
            custom[uid] = [positions[key] for key in ids[uid]]
        selected["custom_xgboost"] = custom
    for name, orders in selected.items():
        audit_orders(name, orders, sizes)
    if commits is not None:
        if not commits or commits - sizes.keys():
            raise ValueError("Unknown or empty commit subset for fault replay")
        cases = [case for case in cases if case["post"] in commits]
    names = ["random"] + list(selected) if "random" in methods else list(selected)
    by_project = {project: [] for project in sorted({c["project"] for c in cases})}
    details = {}
    with tarfile.open(observations, "r:gz") as archive:
        for case in cases:
            u, project = case["post"], case["project"]
            data = evidence["cases"][u]
            ids, baseline, observations_by_mutant = (data[k] for k in
                                                     ("candidate_ids", "qualification", "outcomes"))
            plan_ids = [p["id"] for p in archive_json(archive, f'{case["path"]}/plan.json')["candidates"]]
            if ids != plan_ids or len(ids) != sizes[u] or len(set(ids)) != sizes[u]:
                raise ValueError(f"Frozen candidate order differs for {u}")
            detail = dict(case=case["case"], project=project, qualification=baseline)
            details[u] = detail
            if not baseline["verified"]:
                continue
            triggers = set(baseline["tests"])
            if not triggers or len(observations_by_mutant) != len(ids):
                raise ValueError(f"Incomplete measured observations for {u}")
            verified_kills, unknown = [], []
            for outcomes in observations_by_mutant:
                if len(outcomes) != len(triggers) or any(v not in (None, True, False) for v in outcomes):
                    raise ValueError(f"Invalid trigger observation for {u}")
                verified_kills.append(outcomes.count(True))
                unknown.append(outcomes.count(None))
            upper = [true + possible for true, possible in zip(verified_kills, unknown, strict=True)]
            ordinary = list(stable_observations(archive, case["path"], ids, triggers))
            draws = [draws_for(u, seed, budget) for seed in range(repeats)]
            evaluations = {}
            for name in names:
                orders = ([Random(seed+100001).sample(range(len(ids)), len(ids)) for seed in range(repeats)]
                          if name == "random" else [selected[name][u]] * repeats)
                evaluations[name] = (
                    [detection_rank(order, ordinary, verified_kills, draw)
                     for order, draw in zip(orders, draws, strict=True)],
                    [detection_rank(order, ordinary, upper, draw)
                     for order, draw in zip(orders, draws, strict=True)],
                )
            detail.update(candidate_count=len(ids), measured_pairs=len(ids)*len(triggers),
                          unresolved_pairs=sum(unknown), mutants_killing_trigger=sum(v>0 for v in verified_kills),
                          metrics={name: aggregate([vals], budget) for name, vals in evaluations.items()})
            by_project[project].append(evaluations)

    def summary(entries, total):
        # A rejected baseline has no usable detection observation. Bound the
        # registered cohort with no detection vs. detection at the first step.
        missing = total - len(entries)
        hypothetical = ([budget+1]*repeats, [1]*repeats)
        estimates, cohort_bounds = {}, {}
        for name in names:
            measured = [case[name] for case in entries]
            estimates[name] = aggregate(measured, budget)
            cohort_bounds[name] = aggregate(measured + [hypothetical]*missing, budget)
        return dict(reproduced_commits=len(entries), methods=estimates,
                    registered_cohort_bounds=cohort_bounds)

    sizes_by_project = Counter(c["project"] for c in cases)
    return dict(budget=budget, repeats=repeats, registered_commits=len(cases),
                project_sizes=dict(sizes_by_project),
                all=summary([row for group in by_project.values() for row in group], len(cases)),
                projects={p: summary(group, sizes_by_project[p]) for p, group in by_project.items()},
                cases=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", help="A saved method, or 'all'")
    parser.add_argument("--rankings", type=Path, help="Optional results JSON from frozen_xgb_50.py score")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if min(args.budget, args.repeats) < 1:
        parser.error("Budget and repeats must be positive.")
    print(json.dumps(score(DATA, args.method, args.rankings, args.budget, args.repeats), indent=2))


if __name__ == "__main__":
    main()
