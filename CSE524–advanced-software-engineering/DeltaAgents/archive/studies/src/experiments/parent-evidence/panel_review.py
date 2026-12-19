"""Rank small panels with a short justification, then arbitrate the budget boundary."""
import argparse
import itertools
import json
import math
from pathlib import Path

import contract_review as contract
from paired_review import full,fusion,study,key,read,frozen,rank

OUT=full.WORK/"reasoned-panels"
OUT.mkdir(exist_ok=True)
FILE=("Which tests would exercise an observable change caused by this patch? Compare the actual arguments, "
      "input and expected branch behavior of all tests. First give a short concrete comparison. Then rank "
      "every presented test, most useful first, by its option letter. Each letter must occur once.")
SITE=("Which tests would reveal this mutation's changed behavior after the patch? Compare the actual inputs "
      "to the mutation condition, and use the old kill states as evidence. Give a short concrete comparison, "
      "then rank every presented test, most useful first, by its letter. Each letter must occur once.")


def panels(model,stage):
    inputs=read(study.WORK/"inputs.json")
    rules={r["key"]:r["answer"]["rule"] for r in full.jsonl(contract.OUT/f"{model}-rules-out.jsonl")}
    ranks=ordered(model) if stage=="site" else {}
    rows=[]
    mapping={}
    for c in study.cases():
        uid=c["post"]; inv=inputs[uid]; ts=inv["tests"]
        root=Path(c["path"]); p=read(root/"plan.json")
        ds={t:study.describe(p,study.repo_for(c),t) for t in ts}
        if stage=="site":
            sides=[full.parent_reference(root/d,read(root/d/"pre.json"))[0] for d in ("initial","repeat")]
            parent=full.agree(*sides,"pre")[0]
        def add(file,mid,group,role,context):
            tag=str(len(rows))
            tests={}
            for letter,t in zip("ABCD",group):
                tests[letter]=ds[t]
                if mid:
                    obs=parent["mutants"][mid]["outcomes"].get(t)
                    tests[letter]=dict(ds[t],parent_kill="unknown" if obs is None else
                        "killed" if obs!=parent["original"][t] else "survived")
            alphabet="ABCD"[:len(tests)]
            valid=["".join(s) for s in itertools.permutations(alphabet)]
            schema=dict(type="object",additionalProperties=False,properties=dict(
                comparison=dict(type="string",pattern=r"^[A-Za-z0-9 ,.:_()=/+*!?-]{1,100}$"),order=dict(type="string",enum=valid)),
                required=["comparison","order"])
            rows.append(dict(key=tag,system=FILE if not mid else SITE,prompt=dict(context,tests=tests),schema=schema))
            mapping[tag]=[uid,file,mid,group,role]
        for file in sorted(set(inv["selected"].values())):
            ctx=dict(file=file,patch_contract=rules[uid+"::"+file])
            if stage=="file":
                for rr in range(2):
                    order=sorted(ts,key=lambda t:key(f"panel/{rr}/{t}"))
                    for n in range(0,len(order),4):
                        panel=order[n:n+4]
                        if len(panel)<4:
                            panel=panel+order[:min(4-len(panel),len(order)-len(panel))]
                        for g in (panel,panel[::-1]):
                            add(file,None,g,[],ctx)
            else:
                for mid,loc in inv["selected"].items():
                    if loc!=file: continue
                    order=ranks[uid,file]; cap=math.ceil(len(order)/4)
                    width=min(math.ceil(cap/3),len(order)-cap)
                    inside=list(reversed(order[cap-width:cap]))
                    outside=order[cap:cap+width]
                    for j in range(0,width,2):
                        aa=inside[j:j+2]; bb=outside[j:j+2]
                        panel=sorted(aa+bb,key=lambda t:key("panel/site/"+mid+t))
                        for g in (panel,panel[::-1]):
                            add(file,mid,g,aa,dict(ctx,mutation_trigger=rules[uid+"::"+mid]))
    frozen(OUT/f"{model}-{stage}-map.json",mapping)
    path=OUT/f"{model}-{stage}.jsonl"
    content="".join(json.dumps(r)+"\n" for r in rows)
    if path.exists() and path.read_text()!=content: raise ValueError("Job signature changed")
    path.write_text(content)


def observations(model,stage):
    data=read(OUT/f"{model}-{stage}-map.json")
    receipts={r["key"]:r["answer"]["order"] for r in full.jsonl(OUT/f"{model}-{stage}-out.jsonl")}
    assert data.keys()==receipts.keys()
    for i in range(len(data)):
        uid,file,mid,panel,initial=data[str(i)]
        order=[panel[ord(letter)-65] for letter in receipts[str(i)]]
        assert len(set(order))==len(panel)==len(order)
        yield uid,file,mid,order,initial


def ordered(model):
    pools={}
    for uid,file,mid,order,_ in observations(model,"file"):
        pools.setdefault((uid,file),[]).extend((x,y,1) for x,y in itertools.combinations(order,2))
    return {k:rank({x for a,b,_ in pairs for x in (a,b)},pairs) for k,pairs in pools.items()}


def evaluate(model):
    ranks=ordered(model)
    info=read(study.WORK/"inputs.json")
    site=list(observations(model,"site"))
    schedule={}
    for uid,inv in info.items():
        cap=math.ceil(len(inv["tests"])/4)
        schedule[uid]={k:{m:ranks[uid,file][:cap] for m,file in inv["selected"].items()}
                       for k in ("panel_file","panel_mutant")}
    for a,b in zip(site[::2],site[1::2],strict=True):
        uid,file,mid,first,incumbents=a
        second=b[3]
        assert (uid,file,mid)==b[:3] and incumbents==b[4] and set(first)==set(second)
        # Combine both presentations. On a panel tie keep the shared incumbent.
        choices=sorted(first,key=lambda t:(first.index(t)+second.index(t),t not in incumbents,ranks[uid,file].index(t)))
        winners=choices[:len(incumbents)]
        base=schedule[uid]["panel_mutant"][mid]
        mapping=dict(zip(incumbents,winners,strict=True))
        schedule[uid]["panel_mutant"][mid]=[mapping.get(t,t) for t in base]
    for arm in ("panel_file","panel_mutant"):
        assert sum(len(set(t)) for c in schedule.values() for t in c[arm].values())==14038
    fusion.OUT=OUT/model
    fusion.OUT.mkdir(exist_ok=True)
    frozen(fusion.OUT/"schedules.json",schedule)
    fusion.run()
    fusion.score(result_stem=model+"-panel-review")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("file","site","evaluate"))
    ap.add_argument("--model",default="qwen8",choices=("qwen8","sol"))
    a=ap.parse_args()
    if a.stage=="evaluate": evaluate(a.model)
    else: panels(a.model,a.stage)
