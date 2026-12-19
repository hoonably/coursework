"""Compare production diffs and call-site context with the paired source ranking."""
import argparse
import fcntl
from pathlib import Path
import re
import time

from cohort_data import read, save
from run_sol_direct_rank import CHECK, SWEEP, old_baselines, packet_names
from run_sol_paired_rank import (CONFIGS, FLOOR, MERGES, PREFIX, answer_path, blob,
                                 classify_packet, complete, make_packets, run_one as run_paired, score)
from run_sol_sweep import MODEL, RUN, cohorts, dispatch, quota
from score_sol_sweep import load

VARIANTS = {
    "patch24": CONFIGS["pair24"][1],
    "patch24_trace": CONFIGS["pair24_trace"][1],
    "patch24_calls": CONFIGS["pair24_trace"][1] + " Use listed same-file references as evidence where relevant.",
}
OUTPUT = RUN / "change-context-v1"


def references(source, functions):
    lines = source.decode("utf-8", errors="replace").splitlines()
    result = {}
    for name in sorted(functions):
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            continue
        pattern = re.compile(r"\b" + re.escape(name) + r"\s*\(")
        sites = []
        for i, line in enumerate(lines):
            if (not pattern.search(line) or (i+1 < len(lines) and lines[i+1].startswith("{"))
                    or line.strip().startswith(("//", "/*", "*"))):
                continue
            start, end = max(0, i-2), min(len(lines), i+3)
            sites.append([(n+1, lines[n][:240]) for n in range(start, end)])
            if len(sites) == 4:
                break
        if sites:
            result[name] = sites
    return result


def packets(cases, variants):
    for case in cases:
        uid = case["post"]
        plan = read(Path(case["path"]) / "plan.json")
        for key in packet_names(case):
            original = read(RUN / f"{PREFIX}/packets/r24" / (key+".json"))
            for variant in variants:
                packet = dict(original, production_changes=plan["diffs"])
                if variant == "patch24_calls":
                    names = {}
                    for candidate in packet["candidates"].values():
                        names.setdefault(candidate["file"], set()).add(candidate["function"])
                    packet["same_file_references"] = {
                        path: {side: references(blob(case["project"], plan[side], path), functions)
                               for side in ("pre", "post")} for path, functions in names.items()}
                save(OUTPUT / "packets" / variant / (key+".json"), packet)


def run_one(job):
    variant, key, deadline = job
    packet = read(OUTPUT / "packets" / variant / (key+".json"))
    classify_packet(variant, key, deadline, packet, VARIANTS[variant])


def collect(cases, variants, deadline):
    jobs = [(v, k, deadline) for case in cases for k in packet_names(case) for v in variants]
    missing = [job for job in jobs if not answer_path(*job[:2]).exists()]
    if missing:
        dispatch(missing, run_one, 6, FLOOR, deadline=deadline)
    return sum(answer_path(*job[:2]).exists() for job in jobs), len(jobs)


def enrich(candidate):
    ranks = [x["rank"] for row in candidate["rows"] for x in row["confirmed"].values()]
    if ranks:
        candidate["mean_reciprocal_positive_rank"] = sum(1/r for r in ranks)/len(ranks)
        candidate["rank_sum"] = sum(ranks)
    candidate["hits_at"] = {str(k): sum(r <= k for r in ranks) for k in (5, 10, 20, 50)}
    return candidate


def keys(r):
    return (-r["mean_reciprocal_positive_rank"], -r["hits_at"]["10"],
            r["rank_sum"], r["usage"]["input_tokens"], MERGES.index(r["merge"]))


def expand(subset, deadline):
    selected = read(OUTPUT / "summary.json")["winner"]
    variant, merge = selected["variant"], selected["merge"]
    extra = [case for key,case in subset.items() if key not in SWEEP + CHECK]
    data, _, _ = load(extra, ["24"])
    initial = quota()
    make_packets(extra, ("pair24",))
    packets(extra, (variant,))
    jobs = [(v,k,deadline) for case in extra for k in packet_names(case) for v in ("pair24",variant)]
    pending = [j for j in jobs if not answer_path(*j[:2]).exists()]
    if pending:
        def run_job(job):
            (run_paired if job[0] == "pair24" else run_one)(job)
        dispatch(pending, run_job, 6, FLOOR, deadline=deadline)
    comparable = [c for c in extra if complete(variant,c) and complete("pair24",c)]
    results = {v:enrich(score(v,m,comparable,data)) for v,m in
               ((variant,merge),("pair24","tier_percentile_distance"))} if comparable else {}
    save(OUTPUT/"expansion.json",dict(results=results, cases=[c["post"] for c in comparable],
         completed=sum(answer_path(*j[:2]).exists() for j in jobs), expected=len(jobs),
         baseline=old_baselines(comparable) if comparable else {},
         initial_remaining=initial, final_remaining=quota(), winner=selected))
    print("Finished expansion",len(comparable),"/",len(extra),flush=True)


def final_check(deadline):
    cases = [c for c in cohorts() if c["split"] == "holdout"]
    data, _, _ = load(cases, ["24"])
    paired = read(RUN/PREFIX/"summary.json")["winner"]
    variant, merge = paired["variant"], paired["merge"]
    initial = quota()
    design = dict(variant=variant, merge=merge, initial_remaining=initial,
                  status="Previously used final cohort, untouched by this configuration's parameter selection")
    save(OUTPUT/"final-check-design.json", design)
    make_packets(cases, (variant,))
    jobs = [(variant,k,deadline) for c in cases for k in packet_names(c)]
    pending = [j for j in jobs if not answer_path(*j[:2]).exists()]
    if pending:
        dispatch(pending, run_paired, 6, FLOOR, deadline=deadline)
    finished = [c for c in cases if complete(variant,c)]
    result = enrich(score(variant,merge,finished,data)) if finished else None
    save(OUTPUT/"final-check.json",dict(design, result=result, cases=[c["post"] for c in finished],
         completed=sum(answer_path(*j[:2]).exists() for j in jobs), expected=len(jobs),
         final_remaining=quota()))
    print("Finished final check",len(finished),"/",len(cases),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--expand", action="store_true")
    parser.add_argument("--final-check", action="store_true")
    args = parser.parse_args()
    subset = {c["post"][:8]: c for c in cohorts() if c["split"] == "development"}
    if args.final_check:
        with (OUTPUT / "final-check.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            final_check(args.deadline)
        return
    if args.expand:
        with (OUTPUT / "expand.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            expand(subset, args.deadline)
        return
    sweep, check = ([subset[k] for k in keys] for keys in (SWEEP,CHECK))
    data, _, _ = load(sweep + check, ["24"])
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        report = dict(model=MODEL, effort="low", initial_remaining=quota(), floor=FLOOR,
                      variants=VARIANTS, merges=MERGES,
                      criterion="Maximize mean reciprocal rank over all confirmed positives; then hits@10, rank sum and input tokens")
        save(OUTPUT / "design.json", report)
        packets(sweep, VARIANTS)
        done, total = collect(sweep, VARIANTS, args.deadline)
        old = read(RUN / PREFIX / "summary.json")
        all_variants = ("pair24", "pair8", "pair24_trace", *VARIANTS)
        design = [(v, m) for v in all_variants if all(complete(v, c) for c in sweep) for m in MERGES]
        results = sorted([enrich(score(v, m, sweep, data)) for v,m in design], key=keys)
        report["sweep"] = dict(completed=done, expected=total, results=results, baseline=old_baselines(sweep))
        save(OUTPUT / "summary.json", report)
        if done == total:
            # Always evaluate the best new source policy against the already locked paired baseline.
            winner = next(r for r in results if r["variant"] in VARIANTS)
            v,m = winner["variant"],winner["merge"]
            report.update(winner=dict(variant=v, merge=m), old_locked=old["winner"])
            save(OUTPUT / "locked.json", report)
            print("Selected", v, m, winner["hits_at"], flush=True)
            packets(check, (v,))
            done, total = collect(check, (v,), args.deadline)
            finished = [case for case in check if complete(v,case)]
            report["check"] = dict(completed=done, expected=total,
                                   result=enrich(score(v,m,finished,data)) if finished else None,
                                   baseline=old_baselines(finished) if finished else {})
        report["final_remaining"] = quota()
        report["elapsed_seconds"] = round(time.monotonic()-started,2)
        save(OUTPUT / "summary.json", report)
        print("Saved",OUTPUT / "summary.json","remaining",report["final_remaining"],flush=True)


if __name__ == "__main__":
    main()
