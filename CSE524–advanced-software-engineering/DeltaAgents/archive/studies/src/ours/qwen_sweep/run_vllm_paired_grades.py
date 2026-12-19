"""Independent paired mutation grades, scored with the five numeric label logits."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from run_vllm_paired_rank import CPU_PYTHON, GPU_PYTHON, MODELS, OUT, encode, read, save

RUBRIC = """Assess a hypothetical code edit applied independently at the corresponding site in a parent and changed revision. Estimate whether a shared input or state could make the edited changed revision differ from both the edited parent and the unedited changed revision. Use only supplied code and commit intent. Do not use tools or generate tests. before.same_text_as_after means the source text was identical under that parent anchor.
Return a single digit: 4 concrete evidence of differential behavior; 3 plausible causal path; 2 plausible but missing the revision-dependent link; 1 little supporting evidence; 0 apparent equivalence or unrelated to the revision difference."""
ROOT = OUT/"grade"


def infer(model):
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, envs
    if not envs.VLLM_BATCH_INVARIANT:
        raise ValueError("Batch invariance disabled")
    name, rev = MODELS[model]
    path = Path(HF_HUB_CACHE)/("models--"+name.replace("/","--"))/"snapshots"/rev
    tokenizer = AutoTokenizer.from_pretrained(path,local_files_only=True)
    digits = [tokenizer.encode(str(i),add_special_tokens=False) for i in range(5)]
    if any(len(d)!=1 for d in digits):
        raise ValueError("Grade digit is not a single token")
    ids = [d[0] for d in digits]
    kwargs = dict(temperature=0,max_tokens=1,allowed_token_ids=ids,logprob_token_ids=ids,seed=2021)
    params = SamplingParams(**kwargs)
    started = time.monotonic()
    engine = LLM(model=str(path),dtype="bfloat16",generation_config="vllm",
                 seed=2021,max_model_len=4096,max_num_batched_tokens=16384,max_num_seqs=64,
                 enable_prefix_caching=False, enforce_eager=True,gpu_memory_utilization=.65,
                 disable_log_stats=True)
    load_seconds = time.monotonic()-started
    root = ROOT/model
    tasks = [r for r in read(OUT/"protocol.json")["jobs"] if r["variant"]=="pair24"]
    dataset = {}
    for task in tasks:
        data = read(Path(task["path"]))
        key = task["name"].rsplit("-",1)[0]
        dataset.setdefault((task["stage"],key),[]).extend(
            (alias,{"intent":data["intent"],"candidate":card})
            for alias,card in data["candidates"].items())

    def prompts(cards):
        return [{"prompt_token_ids":tokenizer.encode(tokenizer.apply_chat_template(
                 [{"role":"system","content":RUBRIC},{"role":"user","content":encode(card)}],
                 tokenize=False,add_generation_prompt=True,enable_thinking=False),
                 add_special_tokens=False)} for _,card in cards]

    def predict(cards):
        encoded = prompts(cards)
        if max(len(p["prompt_token_ids"]) for p in encoded)>=4096:
            raise ValueError("Grade prompt exceeded context")
        out=engine.generate(encoded, params, use_tqdm=False)
        scores=[]
        for r in out:
            o=r.outputs[0]
            if len(o.token_ids)!=1 or o.token_ids[0] not in ids or o.logprobs is None:
                raise ValueError("Expected one of the five grade tokens")
            lp=[o.logprobs[0][i].logprob for i in ids]
            if any(not math.isfinite(x) for x in lp):
                raise ValueError("Nonfinite grade scores")
            scores.append((o.token_ids[0],o.finish_reason,lp,len(r.prompt_token_ids)))
        return scores

    probes = [v[0] for v in list(dataset.values())[:4]]
    solo = [predict([p])[0] for p in probes]
    batched = list(reversed(predict(list(reversed(probes)))))
    fixed = list(reversed(predict(list(reversed(probes)))))
    def close(a,b):
        return a[:2]==b[:2] and max(abs(x-y) for x,y in zip(a[2],b[2],strict=True))<=1e-4
    save(root/"runtime.json",dict(load_seconds=load_seconds,
         maximum_logprob_delta=max(abs(x-y) for a,b in zip(solo,batched,strict=True) for x,y in zip(a[2],b[2],strict=True)),
         batch_matches=sum(close(a,b) for a,b in zip(solo,batched,strict=True)),
         fixed_matches=sum(close(a,b) for a,b in zip(fixed,batched,strict=True)),probes=len(probes)))
    if not all(close(a,b) for a,b in zip(fixed,batched,strict=True)):
        raise ValueError("Fixed batch grade repeat was unstable")
    for (stage,uid),cards in dataset.items():
        target=root/stage/(uid+".json")
        if target.exists():
            continue
        start=time.monotonic()
        results={}
        tokens=0
        for offset in range(0,len(cards),64):
            sub=cards[offset:offset+64]
            for (alias,_),(_,_,lp,n) in zip(sub,predict(sub),strict=True):
                results[alias]=lp
                tokens+=n
        save(target,dict(logprobs=results,seconds=time.monotonic()-start,input_tokens=tokens))
        print("grade",model,stage,uid[:8],len(cards),round(time.monotonic()-start,2),flush=True)


def launch(assignments):
    envlib=GPU_PYTHON.parent.parent/"lib/libstdc++.so.6"
    env={**os.environ,"VLLM_BATCH_INVARIANT":"1","VLLM_USE_V2_MODEL_RUNNER":"0",
         "VLLM_ENABLE_V1_MULTIPROCESSING":"0","VLLM_NO_USAGE_STATS":"1","HF_HUB_OFFLINE":"1",
         "LD_PRELOAD":str(envlib),"TOKENIZERS_PARALLELISM":"false","OMP_NUM_THREADS":"2"}
    gpu_rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    devices=dict(row.split(", ",1) for row in gpu_rows.splitlines())
    lease_root=Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    ROOT.mkdir(parents=True,exist_ok=True)
    def worker(item):
        model,gpu=item
        device=devices[gpu]
        with (lease_root/f"{device}.lock").open("a") as lease, (ROOT/f"{model}.log").open("a") as log:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            subprocess.run([str(GPU_PYTHON),"-u","-B",__file__,model],
                           env={**env,"CUDA_VISIBLE_DEVICES":device},stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(assignments)) as pool:
        list(pool.map(worker,assignments))
    subprocess.run([str(CPU_PYTHON),"-B",__file__,"score"],check=True)


def assess():
    import numpy as np
    import tarfile
    from cohort_data import ARCHIVE
    from evaluate import metrics
    from report_sol_rank_metrics import measurements, per_case, aggregate
    from run_sol_sweep import RUN,cohorts
    from score_sol_sweep import load,ranking_row

    all_cases=[c for c in cohorts() if c["split"]!="history"]
    data,_,_=load(all_cases,["24"])
    formulas=("expected","high_grade","4_minus_0")
    report={}
    for model in ("qwen8","qwen4","coder30"):
        root=ROOT/model
        if not all((root/c["split"]/(c["post"]+".json")).is_file() for c in all_cases):
            continue
        def score(formula,stage):
            rows=[]
            for c in all_cases:
                if c["split"]!=stage:
                    continue
                u=c["post"]
                aliases={mid:a for a,mid in read(RUN/"mapping"/(u+".json")).items()}
                lp=read(root/stage/(u+".json"))["logprobs"]
                info=data[u]
                log=np.array([lp[aliases[mid]] for mid in info["ids"]])
                p=np.exp(log-log.max(axis=1,keepdims=True))
                p/=p.sum(axis=1,keepdims=True)
                values={"expected":p@np.arange(5),"high_grade":p[:,3:].sum(axis=1),
                        "4_minus_0":log[:,4]-log[:,0]}[formula]
                row=ranking_row(info,values)
                order=np.lexsort((info["ids"],info["distance"],-values))
                rank=np.argsort(order)+1
                row.update(ids=info["ids"][order].tolist(),positive=rank[info["y"]==1].tolist())
                rows.append(row)
            return rows
        dev={f:score(f,"development") for f in formulas}
        def key(f):
            rows=dev[f]
            positives=[r for row in rows for r in row["positive"]]
            return -sum(row["hits"] for row in rows), -sum(1/r for r in positives), f
        selected=min(formulas,key=key)
        locked=score(selected,"holdout")
        with tarfile.open(ARCHIVE/"observations.tar.gz") as archive:
            case_metrics=[per_case(r["ids"],data[r["post"]],measurements(archive,data[r["post"]]["case"]))
                          for r in locked]
        report[model]=dict(selection=selected,dev={f:metrics(r) for f,r in dev.items()},
                           holdout=aggregate(case_metrics),runtime=read(root/"runtime.json"),
                           elapsed_seconds={phase:sum(read(p)["seconds"] for p in (root/phase).glob("*.json"))
                                            for phase in ("development","holdout")})
    save(ROOT/"summary.json",report)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="launch":
        launch(tuple(tuple(value.split(":",1)) for value in sys.argv[2:])
               or (("qwen8","0"),("qwen4","1")))
    elif mode=="score":
        assess()
    else:
        infer(mode)
