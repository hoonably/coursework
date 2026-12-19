"""Execute a prepared comparison queue, reusing the published blind inference code."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path

from model_jobs import REPORT, SWEEP, WORK, original, study

PYTHON = study.ROOT / ".local/datasets/mutation-selection/model-env/bin/python"


def gpu(stage, index):
    query = ["nvidia-smi", "-i", str(index)]
    uuid = subprocess.check_output(query + ["--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    locks = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "aero/gpu-locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{uuid}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        names = subprocess.check_output(
            query + ["--query-compute-apps=process_name", "--format=csv,noheader"], text=True
        ).splitlines()
        if any(p.strip() and not re.fullmatch(r"GPU[0-9]+", p.strip()) for p in names):
            return
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=uuid,
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            VLLM_BATCH_INVARIANT="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            VLLM_NO_USAGE_STATS="1",
            OMP_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="1",
        )
        lib = PYTHON.resolve().parents[1] / "lib/libstdc++.so.6"
        if lib.is_file():
            env["LD_PRELOAD"] = " ".join(filter(None, [str(lib), env.get("LD_PRELOAD")]))
        worker(stage, "history_prompt_worker.py", ["--batch-size", "8"], env, f"gpu{index}")


def worker(stage, script, options, env, name):
    args = [
        str(PYTHON),
        "-B",
        "-u",
        str(SWEEP / script),
        "--input",
        str(WORK / f"{stage}-jobs.jsonl"),
        "--output",
        str(WORK / f"{stage}-receipts.jsonl"),
        *options,
    ]
    with (WORK / f"{stage}-{name}.log").open("a") as log:
        subprocess.run(args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(stage, workers):
    source = WORK / f"{stage}-jobs.jsonl"
    target = WORK / f"{stage}-receipts.jsonl"
    packets = [json.loads(line) for line in source.read_bytes().splitlines()]
    expected = len(packets)
    if stage == "qwen-control":
        observed = original.checksum(packets)
        registered = study.read(REPORT / "control-registration.json")["qwen_jobs_sha256"]
    else:
        keyed = {r["key"]: dict(r, pair_group=r["key"].rsplit("/", 1)[0]) for r in packets}
        observed = original.checksum(keyed)
        registered = study.read(REPORT / "model-registration.json")["graph_jobs_sha256"]
    if not expected or observed != registered or len({r["key"] for r in packets}) != expected:
        raise ValueError("Prepared jobs differ from registration")
    started = time.time()
    with (WORK / f"{stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage.startswith("sol-"):
            worker(
                stage,
                "history_prompt_sol.py",
                ["--workers", str(workers), "--floor", "0"],
                os.environ.copy(),
                "sol",
            )
        else:
            while not target.exists() or len(target.read_bytes().splitlines()) < expected:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(lambda index: gpu(stage, index), (0, 1)))
                if not target.exists() or len(target.read_bytes().splitlines()) < expected:
                    time.sleep(15)
        if len(target.read_bytes().splitlines()) != expected:
            raise RuntimeError(f"Incomplete {stage}")
        print(f"{stage}: {expected} rows, {time.time() - started:.1f} s this invocation", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["qwen-control", "qwen-graph", "sol-graph"])
    parser.add_argument("--workers", type=int, default=14, help="Concurrent independent Sol sessions")
    args = parser.parse_args()
    run(args.stage, args.workers)
