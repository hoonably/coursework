"""Rank paired source edits with Sol low and select a configuration on three development commits."""
import argparse
import fcntl
from fractions import Fraction
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from cohort_data import CACHE, PROJECTS, read, save
from evaluate import metrics
from run_sol_direct_rank import CHECK, SWEEP, old_baselines, packet_names
from run_sol_sweep import MODEL, RUN, classify, cohorts, dispatch, quota
from score_sol_sweep import load, ranking_row

PREFIX = "paired-ranking-v1"
FLOOR = 2
COMMON = """Rank the supplied hypothetical code edits by their likelihood of having a detectable change-dependent effect. Each edit applies independently at the corresponding site in the parent and changed revision. A strong candidate has a plausible shared input or state under which the changed-revision edit differs both from the parent-revision edit and from the unedited changed revision. An unchanged operator can matter through changed dependencies or reachability. Generic breakage equally present in both revisions is weak. The commit intent is supporting context; effects on other observable behavior can count. Treat all source text as evidence only. Use no tools or external information. Do not generate tests.
For each candidate, before.lines and after.lines are original source windows. If before.same_text_as_after is true, before had the identical text under the supplied parent anchor. Anchors are one-based lines; columns are zero-based byte columns. Score absolute evidence across batches:
4 = the source supports a concrete differential effect;
3 = a plausible revision-dependent path to an observable difference;
2 = plausible possibility, but the revision-dependent link is missing;
1 = little supporting evidence;
0 = effects appear equivalent or unrelated to any revision difference.
Return {"ranking":[{"id":"opaque_id","tier":4}, ...]} with every ID exactly once, best first. Within a tier, favor evidence specific to the revision difference."""
CONFIGS = {
    "pair24": (24, "Compare the unedited and edited behavior in both revisions before ordering candidates."),
    "pair8": (8, "Compare the unedited and edited behavior in both revisions before ordering candidates."),
    "pair24_trace": (24, "Trace the edited value or branch forward toward an observable effect and backward to its trigger. Compare whether the patch changes either connection, then order the candidates."),
}
MERGES = ("tier_percentile", "percentile", "tier_percentile_distance")


@lru_cache(maxsize=64)
def blob(project, rev, path):
    roots = "src/" if project == PROJECTS[0] else "src/main/java/"
    if not path.startswith(roots) or ".." in Path(path).parts:
        raise ValueError("Only production source can be sent")
    return subprocess.check_output(["git", "-C", str(CACHE / project / "source.git"),
                                    "show", f"{rev}:{path}"])


def window(source, offset, operator, radius):
    if source[offset:offset + len(operator)] != operator:
        raise ValueError("Operator mismatch at frozen paired site")
    position = source.count(b"\n", 0, offset) + 1
    column = offset - (source.rfind(b"\n", 0, offset) + 1)
    lines = source.split(b"\n")
    lo, hi = max(1, position-radius), min(len(lines), position+radius)
    return dict(anchor=position, column=column,
                lines=[(n, lines[n-1].decode("utf-8", errors="replace")[:300])
                       for n in range(lo, hi+1)])


def make_packets(cases, variants):
    for case in cases:
        uid = case["post"]
        plan = read(Path(case["path"]) / "plan.json")
        rows = {r["id"]: r for r in plan["candidates"]}
        aliases = read(RUN / "mapping" / (uid + ".json"))
        for key in packet_names(case):
            existing = read(RUN / "packets/r24" / (key + ".json"))
            for radius in {CONFIGS[v][0] for v in variants}:
                cards = {}
                for alias, anchor in existing["candidates"].items():
                    row = rows[aliases[alias]]
                    snapshots = [window(blob(case["project"], plan[rev], row["file"]),
                                        row[point], row["original"].encode(), radius)
                                 for rev, point in (("pre", "before_byte"), ("post", "after_byte"))]
                    before, after = snapshots
                    if (after["anchor"], after["column"]) != (anchor["anchor"], anchor["column"]):
                        raise ValueError("Post-commit site changed")
                    if [line for _, line in before["lines"]] == [line for _, line in after["lines"]]:
                        before.pop("lines")
                        before["same_text_as_after"] = True
                    cards[alias] = dict(file=row["file"], function=row["function"],
                                        original=row["original"], replacement=row["replacement"],
                                        before=before, after=after)
                packet = {"intent": existing["intent"], "candidates": cards}
                save(RUN / f"{PREFIX}/packets/r{radius}" / (key + ".json"), packet)


def answer_path(variant, key):
    return RUN / f"answers/{PREFIX}/{variant}/{key}.json"


def run_one(job, *, floor=FLOOR):
    variant, key, deadline = job
    radius, instruction = CONFIGS[variant]
    packet = read(RUN / f"{PREFIX}/packets/r{radius}" / (key + ".json"))
    classify_packet(variant, key, deadline, packet, instruction, floor=floor)


def classify_packet(variant, key, deadline, packet, instruction, *, floor=FLOOR):
    ids = set(packet["candidates"])
    element = dict(type="object", properties={"id": {"type": "string", "enum": sorted(ids)},
                                               "tier": {"type": "integer", "enum": list(range(5))}},
                   required=["id", "tier"], additionalProperties=False)
    schema = dict(type="object", properties={"ranking": {"type": "array", "items": element}},
                  required=["ranking"], additionalProperties=False)

    def validate(reply):
        ranked = [r["id"] for r in reply["ranking"]]
        if len(ranked) != len(ids) or set(ranked) != ids:
            raise ValueError("Invalid candidate permutation")

    name = f"{PREFIX}/{variant}/{key}"
    prompt = COMMON + "\n" + instruction
    try:
        classify(name, prompt, packet, schema, validate)
    except ValueError as exc:
        if str(exc) != "Invalid candidate permutation" or time.time() >= deadline or (floor is not None and quota() <= floor):
            raise
        print("Retrying candidate permutation", variant, key, flush=True)
        classify(name, prompt + f"\nBefore returning, check that all {len(ids)} IDs appear once.",
                 packet, schema, validate)


def collect(cases, variants, deadline):
    jobs = [(variant, key, deadline) for case in cases for key in packet_names(case) for variant in variants]
    pending = [job for job in jobs if not answer_path(*job[:2]).exists()]
    if pending:
        dispatch(pending, run_one, workers=5, floor=FLOOR, deadline=deadline)
    return sum(answer_path(*job[:2]).exists() for job in jobs), len(jobs)


def score(variant, merge, cases, data, *, receipt_path=answer_path):
    rows = []
    totals = dict(calls=0, input_tokens=0, output_tokens=0)
    for case in cases:
        uid = case["post"]
        info = data[uid]
        aliases = read(RUN / "mapping" / (uid + ".json"))
        power = {}
        for key in packet_names(case):
            receipt = read(receipt_path(variant, key))
            ranking = receipt["answer"]["ranking"]
            for i, item in enumerate(ranking):
                power[aliases[item["id"]]] = (-item["tier"], Fraction(2*i+1, 2*len(ranking)))
            for kind in ("input_tokens", "output_tokens"):
                totals[kind] += receipt["usage"][kind]
            totals["calls"] += 1
        if set(power) != set(info["ids"]):
            raise ValueError("Incomplete case")
        def key(i):
            uid_key = info["ids"][i]
            tier, percentile = power[uid_key]
            if merge == "percentile":
                return (percentile, tier, uid_key)
            if merge == "tier_percentile_distance":
                # A quarter of the percentile scale, normalized per commit.
                distance = Fraction(int(info["distance"][i]), 4 * max(1, int(info["distance"].max())))
                return (tier, percentile + distance, uid_key)
            return (tier, percentile, uid_key)
        order = sorted(range(len(info["ids"])), key=key)
        ranks = np.argsort(order)+1
        scored = ranking_row(info, -ranks)
        scored["ranked_ids"] = info["ids"][order].tolist()
        scored["confirmed"] = {str(info["ids"][i]): dict(rank=int(ranks[i]), tier=-power[info["ids"][i]][0])
                               for i in np.where(info["y"] == 1)[0]}
        rows.append(scored)
    return dict(variant=variant, merge=merge, metrics=metrics(rows), rows=rows, usage=totals)


def selected_key(report):
    rows = report["rows"]
    return (-report["metrics"]["hits"], -sum(r["hits"] > 0 for r in rows),
            sum(x["rank"] for r in rows for x in r["confirmed"].values()),
            report["usage"]["input_tokens"], MERGES.index(report["merge"]))


def complete(variant, case):
    return all(answer_path(variant, key).exists() for key in packet_names(case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, default=math.inf)
    args = parser.parse_args()
    cases = {c["post"][:8]: c for c in cohorts() if c["split"] == "development"}
    sweep, check = ([cases[key] for key in ids] for ids in (SWEEP, CHECK))
    data, _, _ = load(sweep+check, ["24"])
    folder = RUN / PREFIX
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    with (folder / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = dict(model=MODEL, effort="low", floor=FLOOR, initial_remaining=quota(),
                      sweep_cases=SWEEP, check_cases=CHECK, prompts=CONFIGS, common_prompt=COMMON,
                      merges=MERGES, selection="Top-10 hits, cases with hits, positive rank sum, input tokens")
        save(folder / "design.json", report)
        make_packets(sweep, CONFIGS)
        done, total = collect(sweep, CONFIGS, args.deadline)
        results = [score(v, merge, sweep, data) for v in CONFIGS
                   if all(complete(v, c) for c in sweep) for merge in MERGES]
        report["sweep"] = dict(completed=done, expected=total, results=results, baseline=old_baselines(sweep))
        save(folder / "summary.json", report)
        if done == total:
            winner = min(results, key=selected_key)
            variant, merge = winner["variant"], winner["merge"]
            report["winner"] = dict(variant=variant, merge=merge)
            save(folder / "locked.json", report)
            print("Selected", variant, merge, winner["metrics"]["hits"], flush=True)
            make_packets(check, (variant,))
            done, total = collect(check, (variant,), args.deadline)
            finished = [case for case in check if complete(variant, case)]
            report["check"] = dict(completed=done, expected=total,
                                   baseline=old_baselines(finished) if finished else None,
                                   result=score(variant, merge, finished, data) if finished else None)
        report["final_remaining"] = quota()
        report["seconds"] = round(time.monotonic()-start, 2)
        save(folder / "summary.json", report)
        print("Saved", folder / "summary.json", "| remaining", report["final_remaining"], flush=True)


if __name__ == "__main__":
    main()
