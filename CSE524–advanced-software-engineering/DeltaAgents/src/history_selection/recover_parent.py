"""Recover oracle outcomes for C mutations that cannot carry a runtime coverage marker."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from acquire import case_dir, read_stage
from cli_cases import observe
from cohort import PROJECTS, cohort, load, repository, save
from core_suite import CoreSuite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat",action="store_true")
    args=parser.parse_args()
    project = PROJECTS[0]
    repo = repository(project)
    for case in cohort(project):
        folder = case_dir(case)
        plan = load(folder/"plan.json")
        if args.repeat:
            folder = folder/"repeat"
        pre = read_stage(folder,plan,"pre")
        retry = [r for r in plan["candidates"] if pre["mutants"][r["id"]].get("error")]
        if not retry:
            continue
        result = {}
        with TemporaryDirectory() as tmp:
            start = monotonic()
            runner = CoreSuite(plan,repo,"pre",Path(tmp))
            try:
                baseline = runner.observe()
                if any(baseline.get(k)!=v for k,v in pre["original"].items() if v is not None):
                    raise ValueError("Uninstrumented parent build differs on stable originals")
                setup = monotonic()-start
                for row in retry:
                    key = row["id"]
                    at = row["before_byte"]
                    src = runner.sources[row["file"]]
                    old = row["original"].encode()
                    if src[at:at+len(old)]!=old:
                        raise ValueError("Source site mismatch")
                    file = runner.tree/row["file"]
                    file.write_bytes(src[:at]+row["replacement"].encode()+src[at+len(old):])
                    t = monotonic()
                    try:
                        runner.build()
                        build_seconds = monotonic()-t
                        outputs,_ = observe(runner.binaries)
                        result[key] = {"outcomes":outputs,"build_seconds":build_seconds,
                                       "test_seconds":monotonic()-t-build_seconds,"seconds":monotonic()-t}
                    except RuntimeError as exc:
                        result[key] = {"outcomes":{},"error":str(exc),"seconds":monotonic()-t}
                    finally:
                        file.write_bytes(src)
            finally:
                runner.close()
        save(folder/"parent-label-recovery.json",{"setup_seconds":setup,"mutants":result,
                                                  "purpose":"evaluation only; selections retain the original parent history"})
        print(case["case"],len(retry),sum(bool(r["outcomes"]) for r in result.values()))


if __name__=="__main__":
    main()
