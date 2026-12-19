"""Fill the six missing methods for the matched 50-commit comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from codex_blind import key, normalize
from cohort_data import HistoricalSource, read, save
from evaluate import static_features, vector
from extract import BATCH
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
from run_cli_expansion import PROJECT, REPO, ROOT, qwen, job_names
from run_full_cohort import MERGE, VARIANT, chronological, direct_rows, summary
from run_sol_paired_rank import score
from run_sol_sweep import RUN, dispatch, mutant_job
from run_vllm_paired_rank import GPU_PYTHON

SEM = ROOT/"qwen-semantic6"


def frozen():
    cs = read(ROOT/"cohort.json")["cases"]
    if len(cs)!=16 or sum(c["size"] for c in cs)!=543:
        raise ValueError("Expansion population differs from the fixed design")
    return cs


def source(case):
    return HistoricalSource(REPO,[case["java_source"]])


def sol_semantic(cases):
    start=time.monotonic()
    jobs=[]
    for c in cases:
        uid=c["post"]
        repo=source(c)
        plan=read(Path(c["path"])/"plan.json")
        intent=read(RUN/"answers/commit"/(uid+".json"))["answer"]
        rows=sorted(plan["candidates"],key=lambda m:key("full-order/"+m["id"]))
        for offset in range(0,len(rows),24):
            name=f"r24/{uid}-{offset:04}"
            cards={}
            for r in rows[offset:offset+24]:
                alias=key("full-alias/"+r["id"])[:10]
                cards[alias]=dict(file=r["file"],function=r["function"],anchor=r["line"],
                    column=r["column"],old=r["original"],new=r["replacement"],
                    lines=repo.window(uid,r["file"],r["line"],24)["lines"])
            save(RUN/"packets"/(name+".json"),dict(intent=intent,candidates=cards))
            jobs.append(name)
    todo=[name for name in jobs if not (RUN/"answers"/(name+".json")).exists()]
    if todo:
        dispatch(todo,mutant_job,8,None)
    if not all((RUN/"answers"/(name+".json")).exists() for name in jobs):
        raise RuntimeError("Incomplete Sol semantic responses")
    timing=ROOT/"sol-semantic-timing.json"
    if todo or not timing.exists():
        save(timing,dict(seconds=time.monotonic()-start,new_calls=len(todo)))


def launch_semantic(gpu):
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    uuid=dict(row.split(", ",1) for row in rows.splitlines())[str(gpu)]
    locks=Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    locks.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2")
    env.pop("VLLM_BATCH_INVARIANT",None)
    timing=ROOT/"qwen-semantic-timing.json"
    if timing.exists() and read(timing).get("exit_code")==0:
        return
    start=time.monotonic()
    with (locks/f"{uuid}.lock").open("a") as lease,(ROOT/"qwen-semantic.log").open("a") as log:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner = Path(__file__).with_name("extract_cli_qwen.py")
        result=subprocess.run([str(GPU_PYTHON),"-u","-B",str(runner)],
                              env=env,stdout=log,stderr=subprocess.STDOUT)
    save(timing,dict(seconds=time.monotonic()-start,gpu=gpu,exit_code=result.returncode))
    result.check_returncode()


def gather(cases):
    data={}
    matrix={m:{} for m in ("static_xgb","sol_xgb","qwen_xgb")}
    usage={m:{k:0 for k in ("input_tokens","output_tokens")} for m in matrix}

    def add(name,cost):
        for kind in usage[name]:
            usage[name][kind]+=cost[kind]

    def encode(static,commit,mutant):
        return np.column_stack((static,np.tile(vector(commit,COMMIT_FEATURES),(len(static),1)),mutant))

    for c in cases:
        uid=c["post"]
        folder=Path(c["path"])
        truth=read(folder/"labels.json")
        plan=read(folder/"plan.json")
        rows=plan["candidates"]
        ids=np.array([r["id"] for r in rows])
        y=np.array([(-1 if truth[i]["relevant"] is None else int(truth[i]["relevant"])) for i in ids])
        static=np.array([static_features(r) for r in rows],dtype=np.float32)
        data[uid]=dict(ids=ids,y=y,distance=static[:,0],case=c)
        matrix["static_xgb"][uid]=static
        aliases=read(RUN/"mapping"/(uid+".json"))
        intent=read(RUN/"answers/commit"/(uid+".json"))
        add("sol_xgb",intent["usage"])
        sol_labels={}
        for k in job_names(c):
            name="r24/"+k+".json"
            receipt=read(RUN/"answers"/name)
            add("sol_xgb",receipt["usage"])
            packet=read(RUN/"packets"/name)
            sol_labels.update({aliases[a]:v for a,v in normalize(receipt["answer"],packet).items()})
        if set(sol_labels)!=set(ids):
            raise ValueError(f"Sol candidate coverage differs in {uid}")
        ranked=np.asarray([sol_labels[i] for i in ids])
        parts=[np.eye(len(choices),dtype=np.float32)[ranked[:,i]]
               for i,choices in enumerate(MUTANT_FEATURES.values())]
        matrix["sol_xgb"][uid]=encode(static,intent["answer"],np.column_stack(parts))
        q_intent=read(SEM/"intents"/(uid+".json"))
        add("qwen_xgb",q_intent["cost"])
        q_ids, q_features=[],[]
        for offset in range(0,len(ids),BATCH):
            batch=read(SEM/"batches"/f"{uid}-{offset:04}.json")
            add("qwen_xgb",batch["cost"])
            q_ids.extend(batch["ids"])
            q_features.extend([vector(v,MUTANT_FEATURES) for v in batch["settings"]["0"]["decisions"]])
        if q_ids!=ids.tolist():
            raise ValueError(f"Qwen candidate order differs in {uid}")
        matrix["qwen_xgb"][uid]=encode(static,q_intent["result"],q_features)
    return data,matrix,usage


def score_all(cases):
    raw=read(ROOT/"results.json")
    data,matrix,usage=gather(cases)
    for name in matrix:
        tick=time.perf_counter()
        rows=chronological(cases,data,matrix,name,projects=(PROJECT,))
        raw["methods"][name]=dict(summary(rows),usage=usage[name],cpu_seconds=time.perf_counter()-tick)
        timing={"sol_xgb":"sol-semantic-timing.json","qwen_xgb":"qwen-semantic-timing.json"}.get(name)
        if timing is not None:
            raw["methods"][name]["timing"]=read(ROOT/timing)
    for model in ("qwen4","coder30","qwen32"):
        def receipt(v,k):
            return ROOT/model/"answers"/v/(k+".json")
        result=score(VARIANT,MERGE,cases,data,receipt_path=receipt)
        timing_file=ROOT/f"{model}-timing.json"
        timing=read(timing_file) if timing_file.exists() else {
            "gpu":read(ROOT/model/"runtime.json")["physical_gpu"],
            "gpu_batch_seconds":sum(b["seconds"] for b in read(ROOT/model/"history-timing.json")["batches"]),
        }
        raw["methods"][model]=dict(summary(direct_rows(result)),usage=result["usage"],timing=timing)
    save(ROOT/"all-methods-results.json",raw)
    print("Scored all",len(raw["methods"]),"methods",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score",action="store_true")
    args=parser.parse_args()
    cases=frozen()
    with (ROOT/"all-methods.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.score:
            with ThreadPoolExecutor(max_workers=5) as pool:
                futures=[pool.submit(sol_semantic,cases),pool.submit(launch_semantic,0),
                         *(pool.submit(qwen,g,m) for g,m in enumerate(("qwen4","coder30","qwen32"),1))]
                for future in futures:
                    future.result()
        score_all(cases)


if __name__=="__main__":
    main()
