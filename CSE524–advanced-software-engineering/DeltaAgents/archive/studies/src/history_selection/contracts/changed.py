"""Check independently specified examples of the two behaviours the original builds newly satisfied."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

import run
from acquire import lock
from cli_cases import programs
from cohort import repository, save

BANK = run.load(run.HERE / "changed-cases.json")


def inventory():
    groups, previous, _ = run.campaign_inputs()
    inputs = {**previous, "changed.py": run.sha(Path(__file__)), "changed-cases.json": run.sha(run.HERE/"changed-cases.json")}
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    groups = {k: g for k, g in groups.items() if set(programs(g["plan"])).issubset(BANK)}
    if len(groups) != 9:
        raise ValueError("Expected every cut and seq commit")
    return groups, inputs, run.WORK / "changed" / key


def measure(plan, side, repo, out):
    run.CASES = BANK
    run.measure(plan, side, repo, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    groups, inputs, work = inventory()
    repo = repository(run.PROJECT)
    with lock(work/"campaign.lock"):
        started, before = run.stamp(), monotonic()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = {}
            for key, group in groups.items():
                for repeat in ("first", "second"):
                    for side in ("pre", "post"):
                        out = work/key/repeat/(side+".json.gz")
                        if not out.exists():
                            jobs[pool.submit(measure, group["plan"], side, repo, out)] = str(out.relative_to(work))
            failures = {}
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as exc:
                    failures[jobs[job]] = repr(exc)
                print(run.stamp(), jobs[job], failures.get(jobs[job], "ok"), flush=True)
        if jobs:
            save(work/"attempts"/(started.replace(":", "-")+".json"), {"started": started, "ended": run.stamp(),
                 "seconds": monotonic()-before, "scheduled": len(jobs), "failures": failures,
                 "workers": args.jobs, "inputs": inputs})
        if failures:
            raise RuntimeError("Unfinished native rechecks")
        print(work)


if __name__ == "__main__":
    main()
