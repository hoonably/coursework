"""Run the resumable 34-commit offline sweep on a shared queue of local GPUs."""
import argparse
import fcntl
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from cohort_data import WORK, make_protocol, read, save
from extract import tasks

HERE = Path(__file__).resolve().parent


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0,1,2,3])
    parser.add_argument("--inference-python", default=sys.executable)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error("Duplicate GPU indices")
    WORK.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lease = stack.enter_context((WORK/"campaign.lock").open("a"))
        fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
        work = make_protocol()
        started = stamp()
        print(work, flush=True)
        save(work/"status.json", dict(state="running", started=started))
        env = {**os.environ, "HF_HUB_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false",
               "VLLM_NO_USAGE_STATS":"1", "OMP_NUM_THREADS":"2",
               "VLLM_WORKER_MULTIPROC_METHOD":"spawn", "PYTHONUNBUFFERED":"1"}
        processes = []
        try:
            cases = read(work/"protocol.json")["cases"]
            needs_inference = any(not (work/"batches"/(name+".json.gz")).is_file()
                                  for name, *_ in tasks(cases))
            for gpu in (args.gpus if needs_inference else []):
                log = stack.enter_context((work/f"gpu-{gpu}.log").open("a"))
                processes.append(subprocess.Popen([args.inference_python, str(HERE/"extract.py"), str(work),
                                                   str(gpu)], stdout=log, stderr=subprocess.STDOUT, env=env))
            while any(p.poll() is None for p in processes):
                if any(p.returncode not in (None,0) for p in processes):
                    raise RuntimeError(f"GPU worker failed: {[p.poll() for p in processes]}")
                time.sleep(3)
            if any(p.returncode for p in processes):
                raise RuntimeError("GPU worker failure")
            subprocess.run([sys.executable, str(HERE/"evaluate.py"), str(work)], check=True, env=env)
            save(work/"status.json", dict(state="complete", started=started, ended=stamp()))
        except BaseException as error:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                p.wait()
            save(work/"status.json", dict(state="failed", started=started, ended=stamp(), error=str(error)))
            raise


if __name__ == "__main__":
    main()
