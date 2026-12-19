"""Explain the patch once, then schedule tests using file and mutant contracts."""
import argparse
import json
import math
from pathlib import Path

from paired_review import full, fusion, study, frozen, key, read
from cohort_data import save

OUT=full.WORK/"contract-review-v3"
OUT.mkdir(exist_ok=True)
RULE=("Write a compact executable-style trigger condition from this source change. "
      "Give the concrete inputs, branches and observable output differences that matter to regression testing. "
      "Mention common inputs whose output stays the same. Limit to 60 words. Use only the source evidence.")
SITE=("Write a compact rule for when the specified mutation can change observable output on the new revision. "
      "State concrete inputs and boundary values that reach the site and make the two expressions differ. "
      "Limit to 45 words. Use only supplied code.")
GRADE=("Estimate whether each test causes the old and new program to have different observable behavior, "
       "using the patch contract and the concrete test inputs. A changed intermediate value alone is insufficient. "
       "Assign a digit for each test: 0 incompatible, 1 unlikely, 2 plausible, 3 likely, 4 directly exercises "
       "an observable difference. Return grades in the supplied order.")
CONDITIONAL=("For each test estimate the chance of distinguishing this mutant from the unmutated program "
             "on the new revision. Trace the exact argument, input, mutation trigger and prior kill status. "
             "Assign 0 incompatible, 1 unlikely, 2 plausible, 3 likely, 4 directly exposes the mutation. "
             "Return grades in the supplied order.")


def jobs(model, stage):
    pending=[]
    inventory=read(study.WORK/"inputs.json")
    rules={} if stage=="rules" else {r["key"]:r["answer"]["rule"] for r in full.jsonl(OUT/f"{model}-rules-out.jsonl")}
    def add(job_id,system,prompt,field,schema):
        pending.append(dict(key=job_id,system=system,prompt=prompt,schema=dict(type="object",
            properties={field:schema},required=[field],additionalProperties=False)))
    file_scores=grades(model,"file") if stage=="site" else {}
    for c in study.cases():
        uid=c["post"]
        directory=Path(c["path"])
        p=read(directory/"plan.json")
        inventory_row=inventory[uid]
        desc={t:study.describe(p,study.repo_for(c),t) for t in inventory_row["tests"]}
        patches={d["file"]:d["diff"] for d in p["diffs"]}
        muts={m["id"]:m for m in p["candidates"]}
        if stage=="site":
            sides=[full.parent_reference(directory/d,read(directory/d/"pre.json"))[0] for d in ("initial","repeat")]
            parent=full.agree(*sides,"pre")[0]
        for file in sorted(set(inventory_row["selected"].values())):
            patch=patches[file]
            if len(patch)>9000:
                patch=patch[:4500]+"\n[middle omitted]\n"+patch[-4500:]
            file_id=uid+"::"+file
            if stage=="rules":
                add(file_id,RULE,{"file":file,"patch":patch},"rule",dict(type="string",pattern=r"^[A-Za-z0-9 ,.:_()=/+*!?-]{1,240}$"))
            for mid in ([None] if stage=="file" else [m for m,f in inventory_row["selected"].items() if f==file]):
                if stage=="rules":
                    m=muts[mid]
                    add(uid+"::"+mid,SITE,dict(file=file,function=m["function"],context=m["context"],
                        original=m["original"],replacement=m["replacement"],patch=patch),"rule",dict(type="string",pattern=r"^[A-Za-z0-9 ,.:_()=/+*!?-]{1,240}$"))
                    continue
                ts=sorted(desc,key=lambda t:key("contract/panel/"+t))
                context={"patch_contract":rules[file_id],"file":file}
                if stage=="site":
                    cap=math.ceil(len(ts)/4)
                    # Screen twice the final budget before requesting individual decisions.
                    order=sorted(ts,key=lambda t:(-file_scores[file_id][t],key("filter/"+t)))
                    allowed=set(order[:2*cap])
                    ts=[t for t in ts if t in allowed]
                    context["mutation_trigger"]=rules[uid+"::"+mid]
                    context["mutation"]=[muts[mid]["original"],muts[mid]["replacement"]]
                for off in range(0,len(ts),12):
                    subset=ts[off:off+12]
                    payload=[]
                    for t in subset:
                        row=desc[t]
                        if stage=="site":
                            prev=parent["mutants"][mid]["outcomes"].get(t)
                            row=dict(row,parent_kill="unknown" if prev is None else "killed" if prev!=parent["original"][t] else "survived")
                        payload.append(row)
                    job_id=json.dumps([file_id if mid is None else uid+"::"+mid,subset],separators=(",",":"))
                    add(job_id,GRADE if stage=="file" else CONDITIONAL,dict(context,tests=payload),"grades",
                        dict(type="string",pattern=f"^[0-4]{{{len(subset)}}}$"))
    path=OUT/f"{model}-{stage}.jsonl"
    content="".join(json.dumps(j)+"\n" for j in pending)
    if path.exists() and path.read_text()!=content:
        raise ValueError("Frozen inputs changed")
    path.write_text(content)


def grades(model,stage):
    records=full.jsonl(OUT/f"{model}-{stage}-out.jsonl")
    expected={r["key"] for r in full.jsonl(OUT/f"{model}-{stage}.jsonl")}
    assert {r["key"] for r in records}==expected
    out={}
    for r in records:
        uid,ts=json.loads(r["key"])
        out.setdefault(uid,{}).update(zip(ts,map(int,r["answer"]["grades"]),strict=True))
    return out


def evaluate(model):
    f=grades(model,"file")
    m=grades(model,"site")
    plans={}
    for uid,info in read(study.WORK/"inputs.json").items():
        arms={"contract_file":{},"contract_intersection":{},"contract_tiebreak":{}}
        for mid,file in info["selected"].items():
            g=f[uid+"::"+file]; h=m[uid+"::"+mid]
            cap=math.ceil(len(g)/4)
            anchor=sorted(g,key=lambda t:(-g[t],key("filter/"+t)))
            assert set(h)==set(anchor[:2*cap])
            arms["contract_file"][mid]=anchor[:cap]
            # Both a change and a discriminating input are necessary. The
            # add-one prior prevents an uncertain zero from acting as a veto.
            arms["contract_intersection"][mid]=sorted(h,key=lambda t:(-(g[t]+1)*(h[t]+1),-g[t],key("filter/"+t)))[:cap]
            arms["contract_tiebreak"][mid]=sorted(h,key=lambda t:(-g[t],-h[t],key("filter/"+t)))[:cap]
        plans[uid]=arms
    fusion.OUT=OUT/model
    fusion.OUT.mkdir(exist_ok=True)
    frozen(fusion.OUT/"schedules.json",plans)
    assert all(sum(len(set(ts)) for row in plans.values() for ts in row[a].values())==14038 for a in arms)
    fusion.run()
    fusion.score(result_stem=model+"-contract-review")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("rules","file","site","evaluate"))
    ap.add_argument("--model",default="qwen8",choices=("qwen8","sol"))
    a=ap.parse_args()
    if a.stage=="evaluate": evaluate(a.model)
    else: jobs(a.model,a.stage)
