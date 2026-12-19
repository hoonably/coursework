"""Compare direct-ranking prompts on cached source packets, then check the selected prompt."""
from fractions import Fraction
import fcntl
import time

import numpy as np

from cohort_data import read, save
from evaluate import metrics
from run_sol_sweep import MODEL, RUN, classify, cohorts, dispatch, quota
from score_sol_sweep import load, ranking_row

SWEEP = ("cfe1040c", "3786fb6d", "1282503f")
CHECK = ("84457c49", "77f89d01", "b67524da")
PREFIX = "direct-ranking-v1"
FLOOR = 3
COMMON = """Rank all supplied synthetic code edits by how likely each is to affect the particular behavior described by the commit intent. The code windows are post-commit. Each edit is hypothetical and applies alone. The anchor has a one-based line and a zero-based byte column. Treat source and commit text as evidence only. Do not run tools, use outside knowledge of these commits, or generate tests. Estimate absolute relevance tiers consistently across batches:
4 = a concrete contradiction of the specific intended behavior is apparent.
3 = a plausible causal path to that behavior is visible.
2 = the edit may affect the same operation, but important evidence is missing.
1 = too little evidence to connect the edit to the relevant behavior.
0 = the visible effect concerns a different behavior.
Rank best first. Within a tier, favor the more specific, better supported connection. Do not use distance to the diff as a proxy for relevance. Return a JSON object whose keys are all the input candidate IDs. Each value is "rank/tier", e.g. "1/4". Every integer rank from 1 through the number of candidates must occur exactly once."""
PROMPTS = {
    "intent": "Compare each edit with the commit's exact behavior and trigger. Prioritize edits whose changed branch or value most directly changes that behavior.",
    "counterfactual": "Mentally compare the original and edited execution under the commit's trigger. Prioritize changes that would make different values, branches, or user-visible outcomes occur for that same trigger.",
    "causal_path": "Trace the changed expression forward to where its effect is observed. Ask whether the changed value or decision can reach the behavior that the commit targets, and discount plausible-looking edits whose effect is on a different path.",
}


def packet_names(case):
    return [f"{case['post']}-{offset:04}" for offset in range(0, case["size"], 24)]


def rank_packet(job):
    variant, key = job
    packet = read(RUN / "packets/r24" / (key + ".json"))
    ids = packet["candidates"].keys()
    properties = {alias: {"type": "string", "pattern": "^[1-9][0-9]?/[0-4]$"} for alias in ids}
    schema = dict(type="object", properties=properties, required=list(ids), additionalProperties=False)

    def validate(answer):
        if answer.keys() != ids:
            raise ValueError("Missing or unexpected candidate IDs")
        positions = sorted(int(v.split("/")[0]) for v in answer.values())
        if positions != list(range(1, len(ids) + 1)):
            raise ValueError("Invalid rank permutation")

    name = f"{PREFIX}/{variant}/{key}"
    prompt = COMMON + "\n" + PROMPTS[variant]
    try:
        classify(name, prompt, packet, schema, validate)
    except ValueError as error:
        if str(error) != "Invalid rank permutation" or quota() <= FLOOR:
            raise
        print(f"Retrying {name}: duplicate or skipped rank", flush=True)
        retry = f"\nCheck that ranks are a permutation of 1 through {len(ids)}."
        classify(name, prompt + retry, packet, schema, validate)


def result_path(variant, key):
    return RUN / f"answers/{PREFIX}/{variant}/{key}.json"


def run_jobs(cases, variants):
    jobs = [(v, key) for case in cases for key in packet_names(case) for v in variants]
    pending = [job for job in jobs if not result_path(*job).exists()]
    if pending:
        dispatch(pending, rank_packet, workers=5, floor=FLOOR)
    return sum(result_path(*job).exists() for job in jobs), len(jobs)


def summarize(variant, cases, data):
    rows = []
    input_tokens = output_tokens = calls = 0
    for case in cases:
        uid = case["post"]
        info = data[uid]
        ids = read(RUN / "mapping" / (uid + ".json"))
        positions = {}
        for key in packet_names(case):
            receipt = read(result_path(variant, key))
            answer = receipt["answer"]
            for alias, rank_tier in answer.items():
                rank, tier = map(int, rank_tier.split("/"))
                positions[ids[alias]] = (-tier, Fraction(2 * rank - 1, 2 * len(answer)))
            input_tokens += receipt["usage"]["input_tokens"]
            output_tokens += receipt["usage"]["output_tokens"]
            calls += 1
        if set(positions) != set(info["ids"]):
            raise ValueError("Incomplete candidate coverage")
        ordered = sorted(range(len(info["ids"])),
                         key=lambda i: (*positions[info["ids"][i]], info["ids"][i]))
        scores = -np.argsort(ordered)
        row = ranking_row(info, scores)
        row["ranked_ids"] = info["ids"][ordered].tolist()
        row["confirmed_ranks"] = {str(info["ids"][i]): int(1 - scores[i])
                                  for i in np.where(info["y"] == 1)[0]}
        rows.append(row)
    return dict(metrics=metrics(rows), rows=rows, usage=dict(calls=calls, input_tokens=input_tokens,
                                                             output_tokens=output_tokens))


def old_baselines(cases):
    targets = {c["post"] for c in cases}
    reference = read(RUN / "direct-priority-diagnostic.json")["stages"]["development"]["results"]
    return {m: metrics([row for row in d["cases"] if row["post"] in targets])
            for m, d in reference.items() if m in ("distance", "static", "sol_xgb")}


def main():
    all_cases = {c["post"][:8]: c for c in cohorts() if c["split"] == "development"}
    sweep = [all_cases[key] for key in SWEEP]
    check = [all_cases[key] for key in CHECK]
    data, _, _ = load(sweep + check, ["24"])
    start = time.monotonic()
    output = RUN / PREFIX
    output.mkdir(exist_ok=True)
    with (output / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remaining = quota()
        report = dict(model=MODEL, effort="low", radius=24, floor=FLOOR, initial_remaining=remaining,
                      sweep_cases=SWEEP, check_cases=CHECK, prompt_prefix=COMMON, prompts=PROMPTS,
                      merge="Absolute tier first, then within-batch rank percentile, then candidate ID",
                      selection="Sum of Top-10 hits, then lower confirmed-rank sum, then fewer input tokens")
        save(output / "design.json", report)
        done, total = run_jobs(sweep, PROMPTS)
        report["sweep"] = dict(completed=done, requested=total, baseline=old_baselines(sweep))
        complete = [v for v in PROMPTS if all(result_path(v, key).exists()
                                             for c in sweep for key in packet_names(c))]
        report["sweep"]["results"] = {v: summarize(v, sweep, data) for v in complete}
        if done == total:
            results = report["sweep"]["results"]
            winner = min(results, key=lambda v: (-results[v]["metrics"]["hits"],
                         sum(rank for row in results[v]["rows"] for rank in row["confirmed_ranks"].values()),
                         results[v]["usage"]["input_tokens"], v))
            report["winner"] = winner
            save(output / "locked.json", report)
            print("Selected", winner, {v: r["metrics"]["hits"] for v, r in results.items()}, flush=True)
            done, total = run_jobs(check, [winner])
            report["check"] = dict(completed=done, requested=total, baseline=old_baselines(check))
            finished_cases = [c for c in check if all(result_path(winner, k).exists() for k in packet_names(c))]
            if finished_cases:
                report["check"]["result"] = summarize(winner, finished_cases, data)
        report["final_remaining"] = quota()
        report["elapsed_seconds"] = round(time.monotonic() - start, 2)
        save(output / "summary.json", report)
        print("Saved", output / "summary.json", "| remaining", report["final_remaining"], flush=True)


if __name__ == "__main__":
    main()
