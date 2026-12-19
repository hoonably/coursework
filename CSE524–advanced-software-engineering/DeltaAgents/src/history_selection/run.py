"""Generate the registered cohort and collect parent or current native observations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

from acquire import case_dir, collect, lock
from cohort import PROJECTS, cohort, load, prepare, repository, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","history","oracle"))
    parser.add_argument("--project", choices=PROJECTS)
    parser.add_argument("--case", action="append", help="Case ID, e.g. 8 or Csv-4. Repeat to select several.")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel CPU commits")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cases = [c for p in PROJECTS if not args.project or args.project==p for c in cohort(p)]
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if wanted.intersection(map(str,c["ids"]))]
        if wanted - {str(i) for c in cases for i in c["ids"]}:
            parser.error("Unknown case ID for this cohort")
    repos = {p:repository(p) for p in {c["project"] for c in cases}}

    def process(case):
        folder = case_dir(case)
        with lock(folder/(args.stage+".lock")):
            if args.stage=="prepare":
                started = monotonic()
                plan = prepare(case,repos[case["project"]])
                save(folder/"prepare-time.json",{"seconds":monotonic()-started})
                save(folder/"plan.json",plan)
            else:
                plan = load(folder/"plan.json")
                collect(plan,repos[case["project"]],"pre" if args.stage=="history" else "post",folder,args.retry_errors)
            return f"{case['project']} {case['case']}: {len(plan['candidates'])}/{plan['eligible']} paired candidates"

    failed = []
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [(c,pool.submit(process,c)) for c in cases]
        for case, future in jobs:
            try:
                print(future.result(),flush=True)
            except Exception as exc:
                failed.append(case["case"])
                print(f"{case['case']} FAILED: {exc}",flush=True)
    if failed:
        raise SystemExit(f"Failed cases: {', '.join(failed)}")


if __name__ == "__main__":
    main()
