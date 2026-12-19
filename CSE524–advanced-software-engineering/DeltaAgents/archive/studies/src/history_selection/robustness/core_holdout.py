"""Independent CLI workloads for the frozen Coreutils selectors."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

from experiment import ARCHIVE, CACHE, digest, extract, load, repository, save, sha, stamp
from acquire import lock
import cli_cases
from core_suite import CoreSuite

PROJECT="coreutils-18"
WORK=CACHE/"coreutils-holdout"
TEXT=["name|quantity|unit\npear|12|kg\noat|7|box\n","Lime\t3\tblue\nElm\t14\tgreen\n","rose\nfern\ncedar"]
ARGS={
    "seq":[["4","8"],["2","3","14"],["8","-2","2"],["-w","2","2","14"],
           ["-s","/","3","7"],["-f","%.1f","1","0.5","3"],["1.25","0.25","2.25"],["-w","03","02","13"]],
    "cut":[["-c","2-4"],["-c","3,6"],["-b","2,5"],["--complement","-b","2-3"],
           ["-f","2,3"],["-d","|","-f","1,3"],["-s","-d","|","-f","2"],["-d","|","--output-delimiter=/","-f","1,3"]],
    "od":[["-A","n","-t","x1"],["-A","d","-t","u1"],["-t","c","-N","7"],
          ["-t","o1","-w8"],["-A","o","-t","x2"],["-j","1","-N","4","-t","u1"]],
    "tail":[["-n","3"],["-n","+3"],["-c","5"],["-c","+4"],["-n","4","a"],
            ["-q","-n","1","b","sub/a"],["-v","-c","3","a"]],
    "du":[["-b","sub/a"],["-s","-b","a","sub/a"],["-a","-b","sub"],
          ["-c","-b","a","sub/a"],["-s","-B1","b"]],
    "ls":[["-1","sub"],["-d","a","sub"],["-R","sub"],["-F","a","sub"],
          ["-1","-r","sub","a"],["--color=never","-1","b","sub/a"]],
    "expr":[["12","+","7"],["17","-","9"],["4","*","6"],["11","%","4"],["9","<","11"],
            ["pear","=","plum"],["length","cedar"],["substr","garden","2","3"]],
    "cp":[["b","copy-b"],["sub/a","copy-a"],["-f","b","a"],["-i","b","a"],
          ["-R","sub","archive"],["-p","sub/a","copy-p"]],
    "mv":[["b","moved-b"],["sub/a","moved-a"],["-i","b","a"],["-f","b","a"],["sub","moved-dir"]],
    "install":[["b","installed"],["-m","644","sub/a","installed-a"],["-d","new-dir"],
               ["-D","b","nested/file"],["-m","755","a","installed-x"]],
    "rm":[["b"],["-i","b"],["-f","sub/a"],["-r","--","sub"],["-f","a","b"]]
}


def workload(args, text, program):
    inputs=text if program in ("od","tail","cut") else ["n\n","y\n"] if program in ("cp","rm","mv") else [""]
    return {(tuple(argv),stdin) for argv,stdin in product(args[program],inputs)}


def registered_inputs():
    if set(ARGS)!=set(cli_cases.ARGS):
        raise ValueError("Command inventory changed")
    sizes={}
    for program in ARGS:
        previous=workload(cli_cases.ARGS,cli_cases.TEXT,program)
        new=workload(ARGS,TEXT,program)
        if previous & new or not new:
            raise ValueError(f"Repeated earlier input for {program}")
        sizes[program]=len(new)
    return sizes


def signature():
    return digest((sha(Path(__file__))+load(ARCHIVE/"provenance.json")["evidence_sha256"]).encode())


def measure(folder,out,side,repo):
    plan=load(folder/"plan.json")
    fallback=set()
    if side=="pre":
        recovery=folder/"parent-label-recovery.json"
        if recovery.exists():fallback=set(load(recovery)["mutants"])
    started=stamp();t=monotonic()
    with TemporaryDirectory() as work, patch.object(cli_cases,"ARGS",ARGS), patch.object(cli_cases,"TEXT",TEXT):
        runner=CoreSuite(plan,repo,side,Path(work))
        try:
            original=runner.observe()
            setup=monotonic()-t
            mutants={}
            for row in plan["candidates"]:
                key=row["id"];at=monotonic()
                try:
                    if key in fallback:
                        old=runner.sources[row["file"]];op=row["original"].encode();off=row["before_byte"]
                        if old[off:off+len(op)]!=op:raise ValueError("Parent source mismatch")
                        file=runner.tree/row["file"]
                        file.write_bytes(old[:off]+row["replacement"].encode()+old[off+len(op):])
                        try:
                            runner.build();mid=monotonic()
                            outcomes=runner.observe()
                        finally:file.write_bytes(old)
                        bt,tt=mid-at,monotonic()-mid
                    else:
                        outcomes=runner.observe(row)
                        bt,tt=runner.build_seconds,runner.test_seconds
                    if outcomes.keys()!=original.keys():raise ValueError("Missing expected test IDs")
                    mutants[key]={"outcomes":outcomes,"build_seconds":bt,"test_seconds":tt}
                except (RuntimeError,subprocess.TimeoutExpired) as exc:
                    mutants[key]={"outcomes":{},"error":str(exc)[-1300:],"build_seconds":None,"test_seconds":None}
                mutants[key]["seconds"]=monotonic()-at
        finally:runner.close()
    save(out,{"post":plan["post"],"revision":plan[side],"side":side,"original":original,"mutants":mutants,
              "started":started,"ended":stamp(),"seconds":monotonic()-t,"setup_seconds":setup})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs",type=int,default=28)
    args=parser.parse_args()
    if args.jobs<1:parser.error("Worker count must be positive")
    counts=registered_inputs()
    path=WORK/signature();path.mkdir(parents=True,exist_ok=True)
    with lock(path/"launch.lock"),TemporaryDirectory(dir=path) as tmp:
        root=Path(tmp);extract(root)
        plans=sorted((root/PROJECT).iterdir(),key=lambda f:-load(f/"plan.json")["eligible"])
        if len(plans)!=18 or sum(load(f/"plan.json")["eligible"] for f in plans)!=2765:raise ValueError("Invalid cohort")
        repo=repository(PROJECT);started=stamp();t=monotonic();failed={}
        with ProcessPoolExecutor(args.jobs) as pool:
            jobs={}
            for f in plans:
                for rep in ("first","second"):
                    for side in ("pre","post"):
                        out=path/f.name/rep/(side+".json")
                        if out.is_file() and load(out)["post"]==load(f/"plan.json")["post"]:continue
                        jobs[pool.submit(measure,f,out,side,repo)]=str(out.relative_to(path))
            for job in as_completed(jobs):
                key=jobs[job]
                try:job.result()
                except Exception as exc:failed[key]=repr(exc)
                print(stamp(),key,failed.get(key,"ok"),flush=True)
        save(path/"attempts"/(started.replace(":","-")+".json"),{"started":started,"ended":stamp(),"seconds":monotonic()-t,
                                                               "jobs":len(jobs),"workers":args.jobs,"failures":failed,"inputs":counts})
        if failed:raise SystemExit("Incomplete independent workload")
        print(path)


if __name__=="__main__":main()
