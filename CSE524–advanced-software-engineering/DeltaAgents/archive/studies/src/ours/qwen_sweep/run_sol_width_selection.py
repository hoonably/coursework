"""Complete the paired context width sweep and evaluate the development-selected setting."""
import argparse
import fcntl
import math
import time

from cohort_data import save
from run_sol_direct_rank import packet_names, old_baselines
from run_sol_paired_rank import CONFIGS, MERGES, RUN, answer_path, complete, make_packets, run_one, score
from run_sol_sweep import cohorts, dispatch, quota
from score_sol_sweep import load

WIDTHS = (8, 24, 48)


def collect(cases, variants, floor):
    jobs = [(variant, key, math.inf)
            for case in cases for key in packet_names(case) for variant in variants]
    pending = [job for job in jobs if not answer_path(*job[:2]).is_file()]
    if pending:
        make_packets(cases, variants)

        def checked(job):
            # The shared dispatcher checks the allowance as it queues batches. Check
            # again in the worker immediately before sending the next prompt.
            if quota() > floor:
                run_one(job, floor=floor)

        dispatch(pending, checked, 6, floor)
    return dict(completed=sum(answer_path(*j[:2]).exists() for j in jobs), requested=len(jobs))


def stats(result):
    pos = [v["rank"] for row in result["rows"] for v in row["confirmed"].values()]
    result["hits_at"] = {str(k): sum(r <= k for r in pos) for k in (5, 10, 20, 50, 100)}
    result["reciprocal_rank"] = sum(1/r for r in pos)/len(pos) if pos else None
    return result


def selection_key(r):
    return (-r["hits_at"]["10"], -sum(row["hits"] > 0 for row in r["rows"]), -r["reciprocal_rank"],
            r["usage"]["input_tokens"], MERGES.index(r["merge"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--floor", type=int, default=95)
    args = parser.parse_args()
    CONFIGS["pair48"] = (48, CONFIGS["pair24"][1])
    variants = tuple(f"pair{w}" for w in WIDTHS)
    cases = cohorts()
    dev = [c for c in cases if c["split"] == "development"]
    final = [c for c in cases if c["split"] == "holdout"]
    out = RUN/"width-selection"
    out.mkdir(exist_ok=True)
    data, _, _ = load(dev+final, ["24"])
    with (out/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        report = dict(model="gpt-6.2-sol", effort="low", floor=args.floor, radii=WIDTHS, merges=MERGES,
                      initial_remaining=quota(),
                      selection="Top-10 hits, commits with hits, mean reciprocal positive rank, then input tokens")
        save(out/"design.json",report)
        report["development_coverage"] = collect(dev, variants, args.floor)
        fully_measured = [v for v in variants if all(complete(v,c) for c in dev)]
        results = sorted([stats(score(v,m,dev,data)) for v in fully_measured for m in MERGES],
                         key=selection_key)
        report["development"] = results
        report["baselines"] = old_baselines(dev)
        save(out/"summary.json", report)
        if results:
            winner = {key:results[0][key] for key in ("variant","merge")}
            report["winner"] = winner
            save(out/"locked.json", dict(winner, coverage=report["development_coverage"]))
            print("Selected width and merge", winner, results[0]["hits_at"], flush=True)
            if len(fully_measured) == len(variants):
                v,m = winner["variant"],winner["merge"]
                report["final_coverage"] = collect(final, (v,), args.floor)
                finished = [c for c in final if complete(v,c)]
                if finished:
                    report["final"] = stats(score(v,m,finished,data))
        report["final_remaining"] = quota()
        report["seconds"] = round(time.monotonic()-start,2)
        save(out/"summary.json",report)
        print("Saved width sweep","remaining",report["final_remaining"],flush=True)


if __name__ == "__main__":
    main()
