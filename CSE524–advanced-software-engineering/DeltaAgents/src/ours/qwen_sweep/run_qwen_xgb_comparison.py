"""Reproduce the fixed Qwen8B+XGBoost protocol with the other three Qwen checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
from queue import SimpleQueue
import subprocess
import sys
import time

from cohort_data import CACHE, PORTABLE, PROJECTS, REPORT, WORK, HistoricalSource, cli_repository, read, save
from extract import BATCH, LocalQwen, run_batch
from run_vllm_paired_rank import GPU_PYTHON, MODELS

ROOT = CACHE/"qwen-xgb-50"
CLI = CACHE/"commons-cli-expansion"
REPO = CACHE.parents[2]
MODELS_TO_RUN = ("qwen4","coder30","qwen32")


def population():
    portable = PORTABLE / "cohort.json"
    if portable.is_file():
        cases = [dict(c, path=str(PORTABLE / c["path"]), portable=True) for c in read(portable)["cases"]]
        if (len(cases), sum(c["size"] for c in cases)) != (50, 4007):
            raise ValueError("Unexpected portable cohort")
        return cases
    frozen=read(REPORT/"summary.json")["inputs"]
    work=next(p.parent for p in WORK.glob("*/protocol.json") if read(p)["identity"]==frozen)
    old=read(work/"protocol.json")["cases"]
    new=read(CLI/"cohort.json")["cases"]
    cases=old+new
    if (len(cases),sum(c["size"] for c in cases))!=(50,4007):
        raise ValueError("Unexpected cohort")
    return cases


def repository(c):
    if "java_source" in c:
        return HistoricalSource(cli_repository(),[c["java_source"]])
    project=c["project"]
    return HistoricalSource(CACHE/project/"source.git",["src" if project==PROJECTS[0] else "src/main/java"])


def extract(model):
    import torch
    import vllm
    work=ROOT/model
    checkpoint,revision=MODELS[model]
    started=time.monotonic()
    llm=LocalQwen(checkpoint,revision)
    save(work/"runtime.json",dict(checkpoint=checkpoint,revision=revision,torch=str(torch.__version__),
              vllm=vllm.__version__,gpu=os.environ["CUDA_VISIBLE_DEVICES"],load_seconds=time.monotonic()-started))
    for c in sorted(population(),key=lambda c:-c["size"]):
        uid=c["post"]
        intent=work/"intents"/(uid+".json")
        if not intent.exists():
            result,cost=llm.batch("commit_intent",[read(Path(c["path"])/"evidence.json")])
            save(intent,dict(result=result[0],cost=cost))
        source=repository(c)
        for offset in range(0,c["size"],BATCH):
            batch=work/"batches"/f"{uid}-{offset:04}.json"
            if not batch.exists():
                save(batch,run_batch(llm,work,c,offset,6,False,source=source))
        print("Done",c["project"],c["case"],c["size"],flush=True)


def score(model):
    import numpy as np
    from evaluate import static_features, vector
    from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
    from run_full_cohort import chronological, summary
    cases=population()
    data, features = {}, {}
    usage=dict(requests=0,input_tokens=0,output_tokens=0,seconds=0)
    work=ROOT/model
    for case in cases:
        uid=case["post"]
        base=Path(case["path"])
        rows=read(base/"plan.json")["candidates"]
        ids=np.array([r["id"] for r in rows])
        if "java_source" in case:
            truth={k:v["relevant"] for k,v in read(base/"labels.json").items()}
        else:
            truth=read(base/"evaluation.json")
        if ids.size!=case["size"] or set(ids)!=set(truth):
            raise ValueError(f"Labels or population differ for {uid}")
        y=np.array([-1 if truth[i] is None else int(truth[i]) for i in ids])
        static=np.array([static_features(r) for r in rows],dtype=np.float32)
        intent=read(work/"intents"/(uid+".json"))
        costs=[intent["cost"]]
        qids, values=[],[]
        for offset in range(0,len(ids),BATCH):
            part=read(work/"batches"/f"{uid}-{offset:04}.json")
            qids.extend(part["ids"])
            values.extend(vector(m,MUTANT_FEATURES) for m in part["settings"]["0"]["decisions"])
            costs.append(part["cost"])
        if qids!=ids.tolist():
            raise ValueError(f"Candidate order differs for {uid}")
        for cost in costs:
            for k in usage:
                usage[k]+=cost[k]
        features[uid]=np.column_stack((static,np.tile(vector(intent["result"],COMMIT_FEATURES),(len(ids),1)),values))
        data[uid]=dict(ids=ids,y=y,distance=static[:,0],case=case)
    started=time.perf_counter()
    projects=tuple(dict.fromkeys(c["project"] for c in cases))
    rows=chronological(cases,data,{"semantic":features},"semantic",projects=projects)
    assert all(data[p]["case"]["project"]==r["project"] and
               int(data[p]["case"]["date"]) < int(data[r["post"]]["case"]["date"])
               for r in rows for p in r["earlier"])
    result=summary(rows)
    if result["cases"]!=50 or result["positives"]!=76:
        raise ValueError("Evaluation cohort differs")
    save(work/"score.json",dict(result,usage=usage,cpu_seconds=time.perf_counter()-started))


def launch(requested=MODELS_TO_RUN):
    gpu_rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name","--format=csv,noheader"],text=True)
    gpu_queue=SimpleQueue()
    for row in gpu_rows.splitlines():
        gpu_queue.put(row.split(", ",2))
    models=SimpleQueue()
    for m in requested:
        models.put(m)
    locks=Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    locks.mkdir(parents=True,exist_ok=True)
    def run_next(_):
        model=models.get()
        if (ROOT/model/"score.json").is_file() and (ROOT/model/"timing.json").is_file():
            timing=read(ROOT/model/"timing.json")
            if timing["exit_code"] == 0:
                return model,timing
        while True:
            index,uuid,gpu_name=gpu_queue.get()
            try:
                with (locks/f"{uuid}.lock").open("a") as lease:
                    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    names=subprocess.check_output(["nvidia-smi","-i",index,"--query-compute-apps=process_name",
                                                   "--format=csv,noheader"],text=True).splitlines()
                    if any(n and not (n.startswith("GPU") and n[3:].isdigit()) for n in map(str.strip,names)):
                        time.sleep(2)
                        continue
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2")
                    env.pop("VLLM_BATCH_INVARIANT",None)
                    tick=time.monotonic()
                    with (ROOT/f"{model}.log").open("a") as log:
                        proc=subprocess.run([str(GPU_PYTHON),"-u","-B",__file__,"--extract",model],
                                           env=env,stdout=log,stderr=subprocess.STDOUT)
                    status=dict(gpu=int(index),gpu_name=gpu_name,wall_seconds=time.monotonic()-tick,exit_code=proc.returncode)
                    save(ROOT/model/"timing.json",status)
                    if proc.returncode:
                        raise RuntimeError(f"{model} failed, see {ROOT / (model+'.log')}")
                    score(model)
                    return model,status
            except BlockingIOError:
                time.sleep(2)
            finally:
                gpu_queue.put((index,uuid,gpu_name))
    with ThreadPoolExecutor(max_workers=len(requested)) as pool:
        futures=[pool.submit(run_next,i) for i in range(len(requested))]
        outcomes={}
        for i, f in enumerate(futures):
            try:
                model,status=f.result()
                outcomes[model]=status
            except Exception as exc:
                outcomes[f"failure_{i}"]=str(exc)
    return outcomes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract",choices=MODELS_TO_RUN)
    args=parser.parse_args()
    if args.extract:
        extract(args.extract)
        return
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        outcomes=launch()
        complete=set(outcomes)==set(MODELS_TO_RUN)
        save(ROOT/"completion.json",dict(complete=complete,models=outcomes))
        if not complete:
            raise SystemExit("Incomplete Qwen XGBoost campaign")
        print("All Qwen XGBoost modes complete",flush=True)


if __name__=="__main__":
    main()
