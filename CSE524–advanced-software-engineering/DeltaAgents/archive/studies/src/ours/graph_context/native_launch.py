"""Run chronological project workers, scheduling the longest pending projects first on GPUs 0–1."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from queue import Empty, Queue
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from native_run import ROOT, PROJECTS, proposal, read

RUNNER = Path(__file__).with_name("native_run.py")


def worker(model, projects, gpu=None):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    prefix = []
    if gpu is not None:
        uuid = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid",
                                       "--format=csv,noheader"],text=True).strip()
        lockdir = Path(env.get("XDG_STATE_HOME", Path.home()/".local/state"))/"aero/gpu-locks"
        lockdir.mkdir(parents=True,exist_ok=True)
        prefix = ["flock",str(lockdir/(uuid+".lock"))]
        env.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   VLLM_NO_USAGE_STATS="1")
    for project in projects:
        if (ROOT/model/project/"completion.json").is_file():
            continue
        cmd = [*prefix,sys.executable,"-u","-B",str(RUNNER),"run","--model",model,"--project",project]
        with (ROOT/f"{model}-{project}.log").open("a", buffering=1) as log:
            for attempt in range(3):
                log.write(json.dumps(dict(started=time.time(),device=env.get("CUDA_VISIBLE_DEVICES"),
                                          attempt=attempt+1,project=project,model=model))+"\n")
                result = subprocess.run(cmd,env=env,stdout=log,stderr=log)
                if result.returncode == 0:
                    break
                print(model,project,"worker exit",result.returncode,flush=True)
                if attempt < 2:
                    time.sleep(10)
            else:
                raise RuntimeError("See worker log for " + project)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=["qwen8","sol"])
    args = parser.parse_args()
    if not (ROOT/"protocol.json").is_file():
        raise RuntimeError("Freeze native protocol before launching")
    with (ROOT/(args.model+".launcher.lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=3) as pool:
            if args.model == "qwen8":
                queue = Queue()
                baseline = read(proposal.OUTPUT/"results.json")["models"]["qwen8"]["projects"]
                for project in sorted(PROJECTS,key=lambda p:-baseline[p]["e2e"]["full_pipeline"]["total_seconds"]):
                    if not (ROOT/args.model/project/"completion.json").exists():
                        queue.put(project)

                def next_projects(gpu):
                    while True:
                        try:
                            project = queue.get_nowait()
                        except Empty:
                            return
                        worker(args.model,[project],gpu)

                jobs = [pool.submit(next_projects,index) for index in (0,1)]
            else:
                jobs = [pool.submit(worker,args.model,[p]) for p in PROJECTS]
            for task in jobs:
                task.result()


if __name__ == "__main__":
    main()
