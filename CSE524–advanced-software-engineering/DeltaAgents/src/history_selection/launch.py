"""Run the registered experiment and export its results. Execute from any directory."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess
import sys
from time import monotonic

from acquire import WORK
from cohort import HERE, load, save


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus",default="0")
    parser.add_argument("--jobs",type=int,default=8,help="Workers per native stage")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.jobs<1 or args.batch<1:
        parser.error("Worker count and batch size must be positive")
    root = WORK/"run"
    root.mkdir(parents=True,exist_ok=True)
    trial = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output or WORK/"exports"/trial
    attempt = root/"attempts"/trial
    if output.exists():
        parser.error(f"Destination already exists: {output}")
    attempt.mkdir(parents=True)
    with ExitStack() as stack:
        lease = stack.enter_context((WORK/"launch.lock").open("a"))
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another launch is running in this workspace")
        jobs = {}
        receipts = {}
        def start(name,script,*params):
            stream = stack.enter_context((attempt/(name+".log")).open("w"))
            cmd = [sys.executable,str(HERE/script),*map(str,params)]
            receipts[name] = {"cmd":cmd,"started":now()}
            jobs[name] = (subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT),monotonic())
            print(f"{now()} {name}  {stream.name}",flush=True)
        def finish(name):
            proc,t = jobs[name]
            code = proc.wait()
            receipts[name].update(ended=now(),exit=code,seconds=monotonic()-t)
            save(attempt/"stages.json",receipts)
            return code
        campaign_file = root/"campaign.json"
        repeat_file = root/"repeat.json"
        if campaign_file.exists() and repeat_file.exists() and load(campaign_file).get("batch")==args.batch:
            # publish validates native checksums, complete populations, selections and
            # chronological memory. A successful resume preserves original timing.
            start("validate-completed","publish.py","--output",output)
            if finish("validate-completed")==0:
                print(output)
                return
        start("prepare","run.py","prepare","--jobs",args.jobs)
        if finish("prepare"):
            raise SystemExit("Could not prepare all cases")
        (root/"acquisition-ended").unlink(missing_ok=True)
        (root/"acquisition-started").write_text(now()+"\n")
        start("history","run.py","history","--jobs",args.jobs)
        start("oracle","run.py","oracle","--jobs",args.jobs)
        start("agents","campaign.py","--gpus",args.gpus,"--batch",args.batch)
        native_exits = [finish(s) for s in ("history","oracle")]
        (root/"acquisition-ended").write_text(now()+"\n")
        start("repeat","repeat_oracle.py","--jobs",2*args.jobs)
        repeat_exit = finish("repeat")
        gpu_exit = finish("agents")
        if any(native_exits) or repeat_exit or gpu_exit:
            raise SystemExit(f"An experiment stage failed. See {attempt}")
        start("recovery","recover_parent.py")
        if finish("recovery"):
            raise SystemExit(f"Oracle recovery failed. See {attempt}")
        start("repeat-recovery","recover_parent.py","--repeat")
        if finish("repeat-recovery"):
            raise SystemExit(f"Repeated oracle recovery failed. See {attempt}")
        start("export","publish.py","--output",output)
        if finish("export"):
            raise SystemExit(f"Export failed. See {attempt}")
    print(output)


if __name__=="__main__":
    main()
