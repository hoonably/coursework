"""Run or resume the training-free ranking study on the experiment host."""

import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from history_prompt_study import ROOT, WORK, REPORT, choose, inputs, write_jobs

HERE = Path(__file__).resolve().parent
PYTHON = os.environ.get("HISTORY_PYTHON", str(ROOT / ".local/datasets/mutation-selection/model-env/bin/python"))


def run_worker(stage, settings, env, log):
    args = [PYTHON, "-u", "-B", str(HERE / settings[0]),
            "--input", str(WORK / f"{stage}-jobs.jsonl"),
            "--output", str(WORK / f"{stage}-receipts.jsonl"), *settings[1:]]
    with (WORK / log).open("a") as stream:
        subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def gpu_worker(stage, index):
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(index), "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip()
    locks = Path(os.environ.get("XDG_STATE_HOME", Path.home()/".local/state"))/"aero/gpu-locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{uuid}.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        processes = subprocess.check_output(["nvidia-smi","-i",str(index),"--query-compute-apps=process_name",
                                             "--format=csv,noheader"],text=True).splitlines()
        if any(p.strip() and not re.fullmatch("GPU[0-9]+",p.strip()) for p in processes):
            return False
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", VLLM_BATCH_INVARIANT="1",
                   HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", VLLM_NO_USAGE_STATS="1",
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        lib = Path(PYTHON).resolve().parents[1]/"lib/libstdc++.so.6"
        if lib.is_file():
            env["LD_PRELOAD"] = " ".join(filter(None,[str(lib),env.get("LD_PRELOAD")]))
        run_worker(stage, ["history_prompt_worker.py","--batch-size","8"], env, f"{stage}-gpu{index}.log")
        return True


def qwen(stage):
    while True:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            finished = list(pool.map(lambda i: gpu_worker(stage,i),(0,1)))
        if any(finished):
            return
        time.sleep(15)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sol-workers",type=int,default=6)
    args=parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/"campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        record_path = WORK/"campaign.json"
        old = json.loads(record_path.read_text()) if record_path.exists() else {}
        attempt = {"started": time.time(), "stages": {}}
        prior_attempts = old.get("attempts", [old] if old else [])
        receipt = {"started": old.get("started", attempt["started"]), "attempts": [*prior_attempts, attempt]}
        try:
            inputs()  # Input snapshot is portable and does not contain the evaluation labels.
            write_jobs("development")
            t=time.time()
            qwen("development")
            attempt["stages"]["development"]=[t,time.time()]
            choose()
            for stage in ("final-sol","final-qwen"): write_jobs(stage)
            def final(stage):
                t=time.time()
                if stage=="final-qwen": qwen(stage)
                else:
                    run_worker(stage, ["history_prompt_sol.py","--workers",str(args.sol_workers)],
                               os.environ.copy(), "final-sol.log")
                return stage,[t,time.time()]
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(final, stage) for stage in ("final-sol", "final-qwen")]
                errors = []
                for task in concurrent.futures.as_completed(futures):
                    try:
                        name, bounds = task.result()
                        attempt["stages"][name] = bounds
                    except Exception as exc:
                        errors.append(str(exc))
                if errors:
                    raise RuntimeError(" | ".join(errors))
            receipt["status"]="complete"
        except Exception as exc:
            receipt.update(status="failed",error=str(exc))
            raise
        finally:
            receipt["finished"]=time.time()
            attempt["finished"] = receipt["finished"]
            attempt["status"] = receipt["status"]
            receipt["stages"] = attempt["stages"]
            record_path.write_text(json.dumps(receipt,indent=2)+"\n")
            print(receipt,flush=True)


if __name__ == "__main__": main()
