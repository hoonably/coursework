"""Complete the fixed paired ±24 result on all 34 commits and score chronologically."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from cohort_data import CACHE, PROJECTS, REPORT, WORK, read, save
from evaluate import assemble, fit_predict
from run_sol_direct_rank import packet_names
from run_sol_paired_rank import PREFIX, RUN, answer_path, make_packets, run_one, score
from run_sol_sweep import cohorts, dispatch
from run_vllm_paired_rank import (GPU_PYTHON, MODELS, OUT, answer_file, digest, encode)
from score_sol_sweep import FIXED, load

ROOT = CACHE / "full-cohort-paired24"
VARIANT = "pair24"
MERGE = "tier_percentile_distance"


def setup(cases):
    history = [c for c in cases if c["split"] == "history"]
    existing = read(OUT / "protocol.json")
    matched = [j for j in existing["jobs"] if j["variant"] == VARIANT]
    for j in matched:
        if digest(encode(read(Path(j["path"])))) != j["content_hash"]:
            raise ValueError(f"Published source packet changed: {j['name']}")
    make_packets(history, (VARIANT,))
    new = []
    for c in history:
        for name in packet_names(c):
            path = RUN / PREFIX / "packets/r24" / (name + ".json")
            packet = read(path)
            new.append(dict(variant=VARIANT, name=name, stage="history", project=c["project"],
                            system=matched[0]["system"], ids=sorted(packet["candidates"]),
                            path=str(path), content_hash=digest(encode(packet))))
    # Keep the published development probes available without re-running those evaluation jobs.
    save(ROOT/"protocol.json", dict(existing, widths=[VARIANT], jobs=new + matched))
    return history


def sol(history):
    pending = [(VARIANT,k,math.inf) for c in history for k in packet_names(c)
               if not answer_path(VARIANT,k).exists()]
    start = time.time()
    if pending:
        dispatch(pending, lambda j: run_one(j,floor=0), 8, 0)
    save(ROOT/"sol-extension.json",dict(start=start,end=time.time(),new_jobs=len(pending),
                                       complete=sum(answer_path(*j[:2]).exists() for j in pending)))


def qwen():
    indices = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    devices = dict(row.split(", ",1) for row in indices.splitlines())
    env = dict(os.environ, VLLM_BATCH_INVARIANT="1", VLLM_USE_V2_MODEL_RUNNER="0",
               VLLM_ENABLE_V1_MULTIPROCESSING="0", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               VLLM_NO_USAGE_STATS="1", OMP_NUM_THREADS="2", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    cpp = GPU_PYTHON.parent.parent / "lib/libstdc++.so.6"
    if cpp.is_file():
        env["LD_PRELOAD"] = " ".join(filter(None,[str(cpp),env.get("LD_PRELOAD","")]))
    locks = Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    locks.mkdir(parents=True,exist_ok=True)

    def worker(entry):
        model,gpu = entry
        uuid = devices[str(gpu)]
        start = time.time()
        runner = Path(__file__).with_name("run_vllm_paired_rank.py")
        with (locks/f"{uuid}.lock").open("a") as lease, (ROOT/f"{model}.log").open("a") as log:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            status = subprocess.run([str(GPU_PYTHON),"-u","-B",str(runner),"worker","--model",model,
                                     "--gpu",str(gpu),"--history-output",str(ROOT)],stdout=log,
                                    stderr=subprocess.STDOUT,env=dict(env,CUDA_VISIBLE_DEVICES=uuid)).returncode
        return model,dict(exit_code=status,gpu=gpu,seconds=time.time()-start)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(worker,zip(MODELS,range(4),strict=True)))
    save(ROOT/"qwen-extension.json",results)
    if any(r["exit_code"] != 0 for r in results.values()):
        raise RuntimeError(results)


def chronological(cases,data,matrix,arm,settings=FIXED, *, projects=PROJECTS):
    rows = []
    for project in projects:
        earlier = []
        for case in (c for c in cases if c["project"] == project):
            uid = case["post"]
            info = data[uid]
            scores = -info["distance"].astype(float)
            rule, trees = "distance_no_history", 0
            eligible = [u for u in earlier if int(data[u]["case"]["date"]) < int(case["date"])]
            if arm is not None and eligible:
                cut = settings[3:]
                scores, trees, rule = fit_predict(data,matrix[arm],eligible,[uid],settings[0],(cut,))[cut]
            order = np.lexsort((info["ids"],info["distance"],-scores))
            rows.append(dict(post=uid,case=case["case"],project=project,
                             positive_ranks=(np.flatnonzero(info["y"][order]==1)+1).tolist(),
                             earlier=eligible,rule=rule,trees=trees))
            earlier.append(uid)
    return rows


def direct_rows(result):
    return [dict(post=r["post"],case=r["case"],project=r["project"],
                 positive_ranks=sorted(a["rank"] for a in r["confirmed"].values())) for r in result["rows"]]


def summary(rows):
    ranks = [r for c in rows for r in c["positive_ranks"]]
    curve = [sum(rank<=k for rank in ranks)/len(ranks) if ranks else None for k in range(51)]
    return dict(cases=len(rows), positives=len(ranks), rows=rows, recall=curve,
                mean_recall_1_to_50=sum(curve[1:])/50 if ranks else None)


def score_all(cases):
    start = time.perf_counter()
    data,matrix,_ = load(cases,["24"])
    held = {c["post"] for c in cases if c["split"] == "holdout"}
    methods = {}
    for name,arm in (("distance",None),("static_xgb",("static","")),("sol_xgb",("full","24"))):
        tick = time.perf_counter()
        rows = chronological(cases,data,matrix,arm)
        methods[name]=dict(all=summary(rows),last8=summary([r for r in rows if r["post"] in held]),
                           cpu_seconds=time.perf_counter()-tick)
    original = read(REPORT/"summary.json")
    qwen_work = next(p.parent for p in WORK.glob("*/protocol.json") if read(p)["identity"]==original["inputs"])
    q_data,q_matrix,q_cost = assemble(qwen_work,cases)
    locked = original["locked_arms"]["full"]
    q_arm = tuple(locked[key] for key in ("features","initial_radius","extra_radius"))
    q_settings = (locked["depth"], .3, "one", locked["max_trees"], locked["patience"])
    tick = time.perf_counter()
    rows = chronological(cases,q_data,q_matrix,q_arm,q_settings)
    methods["qwen_xgb"] = dict(all=summary(rows),last8=summary([r for r in rows if r["post"] in held]),
        cpu_seconds=time.perf_counter()-tick, usage={k:sum(v[k] for v in q_cost[q_arm].values())
            for k in ("input_tokens","output_tokens","seconds","requests")})
    cost = {"input_tokens":0,"output_tokens":0}
    for c in cases:
        uid=c["post"]
        paths=[RUN/"answers/commit"/(uid+".json"),
               *(RUN/"answers/r24"/(k+".json") for k in packet_names(c))]
        for path in paths:
            for k in cost:
                cost[k]+=read(path)["usage"][k]
    methods["sol_xgb"]["usage"]=cost
    for model in ("sol",*MODELS):
        def receipt(v,k):
            if model=="sol":
                return answer_path(v,k)
            p=ROOT/model/"answers"/v/(k+".json")
            return p if p.exists() else answer_file(model,v,k)

        finished=[c for c in cases if all(receipt(VARIANT,k).exists() for k in packet_names(c))]
        if len(finished)!=len(cases):
            raise ValueError(f"{model} coverage {len(finished)}/{len(cases)}")
        result=score(VARIANT,MERGE,finished,data,receipt_path=receipt)
        rows=direct_rows(result)
        methods[model]=dict(all=summary(rows),last8=summary([r for r in rows if r["post"] in held]),
                            usage=result["usage"])
    save(ROOT/"results.json",dict(cohort=34,candidates=sum(c["size"] for c in cases),
          method=VARIANT,merge=MERGE, xgboost=FIXED, methods=methods,
          cpu_scoring_seconds=time.perf_counter()-start))
    print("Scored",list(methods),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("run","score"))
    args=parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    cases=cohorts()
    assert (len(cases),sum(c["size"] for c in cases))==(34,3464)
    with (ROOT/"run.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.stage=="run":
            history=setup(cases)
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs=(pool.submit(sol,history),pool.submit(qwen))
                for job in jobs:
                    job.result()
        score_all(cases)


if __name__=="__main__":
    main()
