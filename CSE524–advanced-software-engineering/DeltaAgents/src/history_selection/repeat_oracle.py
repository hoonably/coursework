"""Repeat the full reference matrix independently of all ranking and filter decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from datetime import datetime, timezone

from acquire import WORK, case_dir, collect, lock
from cohort import PROJECTS, cohort, load, repository, save


def measure(plan, side, repo):
    folder=case_dir(plan)/"repeat"
    with lock(folder/(side+".lock")):
        collect(plan,repo,side,folder,False)
    return [plan["case"],side]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=16)
    args=parser.parse_args()
    if args.jobs<1:
        parser.error("--jobs must be positive")
    plans = [load(case_dir(c)/"plan.json") for p in PROJECTS for c in cohort(p)]
    repos = {p:repository(p) for p in PROJECTS}
    tasks = [(p,side) for p in sorted(plans,key=lambda p:-p["eligible"]) for side in ("pre","post")]
    started = datetime.now(timezone.utc).isoformat()
    t=monotonic()
    failures={}
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs={pool.submit(measure,p,s,repos[p["project"]]):(p["case"],s) for p,s in tasks}
        for job in as_completed(jobs):
            try:
                print(*job.result(),flush=True)
            except Exception as exc:
                failures["/".join(jobs[job])]=repr(exc)
                print(jobs[job],exc,flush=True)
    save(WORK/"run/repeat.json",{"started":started,"ended":datetime.now(timezone.utc).isoformat(),
                                     "wall_seconds":monotonic()-t,"tasks":len(tasks),"failures":failures})
    if failures:
        raise SystemExit("Incomplete reference repeat")


if __name__=="__main__":
    main()
