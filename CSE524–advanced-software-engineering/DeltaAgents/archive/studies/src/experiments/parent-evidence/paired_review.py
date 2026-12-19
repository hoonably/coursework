"""File-level test tournaments followed by a mutant-specific challenge at the cutoff."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import qwen_choice as choice
from blind_order import key
from cohort_data import read, save

fusion = choice.fusion
full = fusion.full
study = choice.study
OUT = full.WORK / "paired-review"
OUT.mkdir(exist_ok=True)
FILE = ("Compare the two regression tests for this patch. Prefer the concrete input whose observable behavior "
        "would differ between the parent and the new program. Trace the actual options, input data, branch, "
        "and possible output. Merely covering changed code or mentioning a name is insufficient. "
        "Choose the more useful test even when uncertain. Answer A or B.")
MUT = ("Select one test to execute against this specific mutant on the new revision. A useful test both "
       "distinguishes the mutant from the new unmutated program and produces a different observation from "
       "this mutant on the parent. Trace the patch, the mutation and the concrete input. Use parent kill status "
       "as evidence, considering gained as well as lost kills. Answer A or B.")


def excerpt(diff):
    lines = [s for s in diff.splitlines() if s.startswith(('+', '-', '@@'))]
    s = '\n'.join(lines)
    return s if len(s) <= 4200 else s[:2050] + '\n[...middle omitted...]\n' + s[-2050:]


def frozen(path, obj):
    if path.exists() and read(path) != obj:
        raise ValueError(f"Frozen input changed: {path}")
    if not path.exists():
        save(path, obj)


def add(rows, uid, file, mid, a, b, ctx, descriptions, statuses=None):
    def desc(t):
        return descriptions[t] + ("" if statuses is None else "\nParent kill: " + statuses[t])
    for x, y in ((a,b), (b,a)):
        rows.append(dict(uid=uid,file=file,mid=mid,a=x,b=y,
                         prompt=ctx+"\nTest A: "+desc(x)+"\nTest B: "+desc(y)))


def rank(tests, pairs):
    # A regularized Bradley-Terry estimate discounts wins against weak opponents.
    ts = sorted(tests)
    idx = {t:i for i,t in enumerate(ts)}
    aa, bb, wins = zip(*pairs)
    a, b = np.array([idx[t] for t in aa]), np.array([idx[t] for t in bb])
    y = np.array(wins, dtype=float)
    def objective(v):
        d = v[a]-v[b]
        err = expit(d)-y
        grad = v + np.bincount(a,err,len(v)) - np.bincount(b,err,len(v))
        return (np.logaddexp(0.,d).sum()-d@y + v@v/2, grad)
    result = minimize(objective,np.zeros(len(ts)),jac=True,method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return sorted(ts,key=lambda t:(-round(float(result.x[idx[t]]),7),key("filter/"+t)))


def answers(stage, model):
    rows = read(OUT/f"{model}-{stage}.json")
    if model == "qwen8":
        decisions = {}
        sha = study.digest(rows)
        for n in (0,1):
            receipt = read(OUT/f"{model}-{stage}-{n}.json")
            assert receipt["sha"] == sha
            decisions.update(receipt["answers"])
    else:
        decisions = {}
        for result in full.jsonl(OUT/f"{model}-{stage}-answers.jsonl"):
            for i, letter in zip(map(int,result['key'].split('_')),result['answer']['choices'],strict=True):
                decisions[str(i)] = letter
    if set(decisions) != set(map(str,range(len(rows)))):
        raise RuntimeError("Incomplete responses")
    return [(r,decisions[str(i)]) for i,r in enumerate(rows)]


def shared(model):
    comparisons = defaultdict(list)
    for r,answer in answers("file",model):
        comparisons[r["uid"],r["file"]].append((r["a"],r["b"], int(answer=="A")))
    return {k: rank({x for a,b,_ in pairs for x in (a,b)},pairs) for k,pairs in comparisons.items()}


def register(model, stage):
    info = read(study.WORK/"inputs.json")
    ranking = shared(model) if stage=="mutant" else None
    rows = []
    for c in study.cases():
        uid = c["post"]
        directory = Path(c["path"])
        p = read(directory/"plan.json")
        tests = info[uid]["tests"]
        desc = {t:json.dumps(study.describe(p,study.repo_for(c),t),ensure_ascii=False) for t in tests}
        patches = {d["file"]:excerpt(d["diff"]) for d in p["diffs"]}
        if stage == "file":
            for file in sorted(set(info[uid]["selected"].values())):
                for rr in range(6):
                    order = sorted(tests,key=lambda t:key(f"pair/{rr}/{t}"))
                    if len(order)%2:
                        order.append(order[0])
                    for a,b in zip(order[::2],order[1::2],strict=True):
                        add(rows,uid,file,None,a,b,"File: "+file+"\nChanged lines:\n"+patches[file],desc)
        else:
            sides = [full.parent_reference(directory/d, read(directory/d/"pre.json"))[0] for d in ("initial","repeat")]
            parent = full.agree(*sides,"pre")[0]
            mutants = {m["id"]:m for m in p["candidates"]}
            for mid, file in info[uid]["selected"].items():
                m = mutants[mid]
                order = ranking[uid,file]
                cap = math.ceil(len(tests)/4)
                margin = min(math.ceil(cap/3),len(order)-cap)
                killed = parent["mutants"][mid]["outcomes"]
                status = {t:("unknown" if killed.get(t) is None else "killed" if killed[t]!=parent["original"][t] else "survived") for t in tests}
                ctx = (f"File: {file}\nChanged lines:\n{patches[file]}\nMutation: {m['original']} -> {m['replacement']}"
                       f"\nSite context:\n{m['context'][:640]}")
                for j in range(margin):
                    add(rows,uid,file,mid,order[cap-1-j],order[cap+j],ctx,desc,status)
    frozen(OUT/f"{model}-{stage}.json", rows)


def infer(stage, shard):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rows = read(OUT/f"qwen8-{stage}.json")
    tokenizer = AutoTokenizer.from_pretrained(choice.MODEL,revision=choice.REVISION,local_files_only=True,padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(choice.MODEL,revision=choice.REVISION,local_files_only=True,dtype=torch.bfloat16,device_map="cuda:0").eval()
    ids = [tokenizer.encode(k,add_special_tokens=False) for k in "AB"]
    assert all(len(x)==1 for x in ids)
    selectors = [x[0] for x in ids]
    indices = list(range(shard,len(rows),2))
    out = {}
    tokens = 0
    start = time.time()
    with torch.inference_mode():
        for off in range(0,len(indices),16):
            ix = indices[off:off+16]
            prompts = [tokenizer.apply_chat_template([dict(role="system",content=FILE if stage=="file" else MUT),
                dict(role="user",content=rows[i]["prompt"])],tokenize=False,add_generation_prompt=True,enable_thinking=False) for i in ix]
            x = tokenizer(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to(model.device)
            logits = model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,selectors]
            tokens += int(x.attention_mask.sum())
            out.update({str(i):"AB"[v] for i,v in zip(ix,logits.argmax(-1).tolist(),strict=True)})
    save(OUT/f"qwen8-{stage}-{shard}.json",dict(answers=out,tokens=tokens,start=start,end=time.time(),sha=study.digest(rows)))


def freeze(model):
    comparisons = answers("mutant",model)
    rankings = shared(model)
    info = read(study.WORK/"inputs.json")
    swaps = defaultdict(list)
    for (r,v),(s,w) in zip(comparisons[::2],comparisons[1::2],strict=True):
        assert (r["a"],r["b"])==(s["b"],s["a"]) and r["mid"]==s["mid"]
        if v=="B" and w=="A":
            swaps[r["uid"],r["mid"]].append((r["a"],r["b"]))
    plans = {}
    for uid,i in info.items():
        plans[uid] = {"file_tournament":{}, "targeted_challenge":{}}
        for mid,file in i["selected"].items():
            order = rankings[uid,file]
            assert set(order)==set(i["tests"])
            cap = math.ceil(len(order)/4)
            base = order[:cap]
            switch = dict(swaps[uid,mid])
            combined = [switch.get(t,t) for t in base]
            assert len(set(combined))==cap
            plans[uid]["file_tournament"][mid]=base
            plans[uid]["targeted_challenge"][mid]=combined
    fusion.OUT = OUT/model
    fusion.OUT.mkdir(exist_ok=True)
    for arm in next(iter(plans.values())):
        assert sum(len(tests) for c in plans.values() for tests in c[arm].values())==14038
    frozen(fusion.OUT/"schedules.json",plans)
    fusion.run()
    fusion.score(result_stem=model+"-paired-review")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("prepare","infer","evaluate"))
    ap.add_argument("--stage",choices=("file","mutant"))
    ap.add_argument("--model",default="qwen8", choices=("qwen8","sol"))
    ap.add_argument("--shard",type=int,choices=(0,1))
    a=ap.parse_args()
    if a.action=="prepare": register(a.model,a.stage)
    elif a.action=="infer": infer(a.stage,a.shard)
    else: freeze(a.model)
