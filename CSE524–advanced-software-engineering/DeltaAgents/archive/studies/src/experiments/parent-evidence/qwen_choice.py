"""Compare tests four at a time per file, then fuse with static and mutant ranks."""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path

import qwen_hybrid as fusion
from blind_order import key
from cohort_data import read, save

study = fusion.study
OUT = fusion.OUT / "choice"
OUT.mkdir(exist_ok=True)
SYSTEM = ("Select the single test most likely to exercise the behavior modified by the patch and "
          "expose an observable difference. Compare the concrete inputs, branches and assertions. "
          "A matching name alone is insufficient. Answer with one option letter.")
MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = ("choice_file","choice_static","choice_hybrid")


def prepare():
    jobs=[]
    for c in study.cases():
        info=read(study.WORK/"inputs.json")[c["post"]]
        plan=read(Path(c["path"])/"plan.json")
        descriptions={t:json.dumps(study.describe(plan,study.repo_for(c),t),ensure_ascii=False) for t in info["tests"]}
        patches={p["file"]:p["diff"][:1400] for p in plan["diffs"]}
        for file in sorted(set(info["selected"].values())):
            for round_id in range(2):
                order=sorted(descriptions,key=lambda t:key(f"choice-v1/{round_id}/{t}"))
                for i in range(0,len(order),4):
                    batch=order[i:i+4]
                    # Pad only a short final group with other real tests. Count
                    # the padded opponents solely as context, not extra votes.
                    context=batch+order[:min(4-len(batch),len(order)-len(batch))]
                    for candidates in (context,list(reversed(context))):
                        msg="File: "+file+"\nPatch:\n"+patches[file]+"\nTests:\n"+"\n".join(
                            f"{chr(65+j)}. {descriptions[t]}" for j,t in enumerate(candidates))
                        jobs.append(dict(uid=c["post"],file=file,candidates=candidates,counted=batch,prompt=msg))
    save(OUT/"jobs.json",jobs)


def predict(shard):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    jobs=read(OUT/"jobs.json")
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True,padding_side="left")
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,local_files_only=True,dtype=torch.bfloat16,device_map="cuda:0").eval()
    ids=[tok.encode(ch,add_special_tokens=False) for ch in "ABCD"]
    assert all(len(x)==1 for x in ids)
    indices=list(range(shard,len(jobs),2))
    result=[]
    started=time.time()
    tokens=0
    with torch.inference_mode():
        for offset in range(0,len(indices),16):
            batch=indices[offset:offset+16]
            prompts=[tok.apply_chat_template([dict(role="system",content=SYSTEM),dict(role="user",content=jobs[i]["prompt"])],add_generation_prompt=True,enable_thinking=False, tokenize=False) for i in batch]
            x=tok(prompts,padding=True,add_special_tokens=False,return_tensors="pt").to(model.device)
            tokens+=int(x.attention_mask.sum())
            logits=model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]].float().tolist()
            for i,values in zip(batch,logits,strict=True):
                result.append([i,values[:len(jobs[i]["candidates"])]])
    save(OUT/f"shard-{shard}.json",dict(scores=result,tokens=tokens,start=started,end=time.time(),input_digest=study.digest(jobs)))


def freeze(*, boundary=False):
    jobs=read(OUT/"jobs.json")
    outputs=[read(OUT/f"shard-{i}.json") for i in range(2)]
    assert all(r["input_digest"]==study.digest(jobs) for r in outputs)
    scores={}
    logits=dict(pair for r in outputs for pair in r["scores"])
    assert len(logits)==len(jobs)
    for i in range(0,len(jobs),2):
        a,b=jobs[i:i+2]
        assert a["candidates"]==b["candidates"][::-1]
        values=[(v+w)/2 for v,w in zip(logits[i],reversed(logits[i+1]),strict=True)]
        # Fraction of opponents outranked after position reversal.
        ranked=fusion.midranks(dict(zip(a["candidates"],values,strict=True)))
        sums=scores.setdefault((a["uid"],a["file"]),Counter())
        sums.update({t:ranked[t] for t in a["counted"]})
    fusion.full.ev.save_bundle(Path(__file__).with_name("qwen-choice-grades.json.gz"),
                               dict(model=MODEL,revision=REVISION,shards=outputs))
    mapping=read(fusion.full.OUT/"mapping.json")
    qwork,_,_=fusion.full.model_paths("qwen8")
    mutant={}
    for r in fusion.full.jsonl(qwork/"answers.jsonl"):
        uid,mid,ts=mapping[r["key"]]
        mutant.setdefault((uid,mid),{}).update(zip(ts,map(int,r["answer"]["grades"]),strict=True))
    inv=read(study.WORK/"inputs.json")
    plans={}
    queried={"tie_break":set(),"tie_half":set()}
    model_rows=fusion.full.jsonl(qwork/"answers.jsonl") if boundary else []
    packet_for_test={(uid,mid,t):tag for tag,(uid,mid,ts) in mapping.items() for t in ts} if boundary else {}
    for c in study.cases():
        uid=c["post"];info=inv[uid];ts=info["tests"];cap=math.ceil(len(ts)/4)
        plan=read(Path(c["path"])/"plan.json")
        ir=fusion.full.matched.retrieval(plan,study.repo_for(c),ts,info["selected"])
        arms={a:{} for a in (queried if boundary else ARMS)}
        for mid,file in info["selected"].items():
            f=scores[uid,file]
            assert set(f)==set(ts)
            file_grade=fusion.midranks(f)
            mut_grade=fusion.midranks(mutant[uid,mid])
            choice=sorted(ts,key=lambda t:(-f[t],key("filter/"+t)))
            fused=sorted(ts,key=lambda t:(-file_grade[t]-mut_grade[t],key("filter/"+t)))
            if boundary:
                threshold=f[choice[cap-1]]
                higher=[t for t in choice if f[t]>threshold]
                ties=[t for t in choice if f[t]==threshold]
                slots=cap-len(higher)
                for arm,keep in (("tie_break",0),("tie_half",slots//2)):
                    locked=ties[:keep]
                    remaining=ties[keep:]
                    if len(remaining)>slots-keep:
                        queried[arm].update(packet_for_test[uid,mid,t] for t in remaining)
                        remaining=sorted(remaining,key=lambda t:(-mutant[uid,mid][t],key("filter/"+t)))
                    arms[arm][mid]=higher+locked+remaining[:slots-keep]
                continue
            arms["choice_file"][mid]=choice[:cap]
            for arm,semantic in (("choice_static",choice),("choice_hybrid",fused)):
                # Equal weight for the three rankers. Unlisted tests receive zero.
                votes=Counter()
                for order in (info["lexical"][mid],ir[mid],semantic[:cap]):
                    votes.update({t:1/(cap+j) for j,t in enumerate(order,1)})
                arms[arm][mid]=sorted(votes,key=lambda t:(-votes[t],key("filter/"+t)))[:cap]
        plans[uid]=arms
    for arm in next(iter(plans.values())):
        assert sum(len(set(x)) for v in plans.values() for x in v[arm].values())==14038
    target_dir=OUT/"boundary" if boundary else OUT
    target_dir.mkdir(exist_ok=True)
    if boundary:
        save(target_dir/"usage.json",{arm:dict(required_mutant_packets=len(keys),
            input_tokens=sum(r["input_tokens"] for r in model_rows if r["key"] in keys),
            output_tokens=sum(r["output_tokens"] for r in model_rows if r["key"] in keys)) for arm,keys in queried.items()})
    target=target_dir/"schedules.json"
    if target.exists() and read(target)!=plans:raise ValueError("Changed frozen schedule")
    save(target,plans)
    save(OUT/"usage.json",dict(input_tokens=sum(r["tokens"] for r in outputs),requests=len(jobs),
                                seconds=max(r["end"] for r in outputs)-min(r["start"] for r in outputs)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","predict","freeze","run","score"))
    parser.add_argument("--shard",type=int,choices=(0,1))
    parser.add_argument("--boundary",action="store_true")
    args=parser.parse_args()
    if args.stage=="predict":predict(args.shard)
    elif args.stage=="freeze":freeze(boundary=args.boundary)
    elif args.stage in ("run","score"):
        fusion.OUT=OUT/"boundary" if args.boundary else OUT
        if args.stage=="score":
            fusion.score(result_stem="qwen-choice-boundary" if args.boundary else "qwen-choice")
        else:fusion.run()
    else:globals()[args.stage]()
