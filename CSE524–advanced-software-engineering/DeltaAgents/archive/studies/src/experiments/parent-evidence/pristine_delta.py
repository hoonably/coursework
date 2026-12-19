"""Use one pristine child execution per test, then freeze every mutant schedule."""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from paired_review import full,fusion,study,read,frozen,key
from behavior_neighbors import qwen_votes
from interface_prior import priors,anchors,test_tokens
from online_budget import load_priors
from cohort_data import save
from core_suite import CoreSuite
from java_suite import JavaSuite
import qwen_choice as choice


def public_order(model):
    if model=="qwen8":
        return qwen_votes()
    tasks=read(choice.OUT/"jobs.json")
    result={}
    rows=full.jsonl(full.WORK/"sol-choice-letters"/"answers.jsonl")
    if {int(r["key"]) for r in rows}!=set(range(len(tasks))):
        raise ValueError("Incomplete Sol file decisions")
    for r in rows:
        job=tasks[int(r["key"])]
        winner=job["candidates"][ord(r["answer"]["choice"])-65]
        score=result.setdefault((job["uid"],job["file"]),{})
        for t in job["counted"]:
            score[t]=score.get(t,0)+int(t==winner)
    return result


def pristine(job):
    c,ts,path=job
    if path.exists(): return
    start=monotonic(); p=read(Path(c["path"])/"plan.json")
    with TemporaryDirectory() as work:
        backend=CoreSuite if p["language"]=="C" else JavaSuite
        runner=backend(p,study.repo_for(c),"post",Path(work))
        try: observed=runner.observe(tests=set(ts))
        finally:
            if isinstance(runner,CoreSuite): runner.close()
    if set(observed)-set(ts): raise ValueError("Extra original test")
    save(path,dict(observed={t:observed.get(t) for t in ts},seconds=monotonic()-start))


def orders(model, controls=False):
    info,_,individual=load_priors(model)
    votes=public_order(model)
    original_root=full.WORK/"pristine-originals"
    original_root.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(pristine,[(c,info[c["post"]]["tests"],original_root/(c["post"]+".json")) for c in study.cases()]))
    plans={}
    original_runs={}
    for c in study.cases():
        uid=c["post"];inv=info[uid];ts=inv["tests"];cap=math.ceil(len(ts)/4)
        root=Path(c["path"]);p=read(root/"plan.json")
        sides=[full.parent_reference(root/d,read(root/d/"pre.json"))[0] for d in ("initial","repeat")]
        parent=full.agree(*sides,"pre")[0]
        receipt=read(original_root/(uid+".json"));new=receipt["observed"];original_runs[uid]=receipt
        drift={t:bool(new[t] is not None and parent["original"][t]!=new[t]) for t in ts}
        desc={t:test_tokens(study.describe(p,study.repo_for(c),t)) for t in ts}
        interfaces={}
        for item in p["diffs"]:
            l=item["diff"].splitlines()
            interfaces[item["file"]]=anchors(x[1:] for x in l if x.startswith("+"))^anchors(x[1:] for x in l if x.startswith("-"))
        names=("delta_text","delta_file","delta_individual","delta_hybrid","delta_hybrid_soft")
        if controls:
            names=("joint_without_drift","delta_text_parent")
        arms={a:{} for a in names}
        for mid,file in inv["selected"].items():
            affinity=priors(p,mid,ts,parent)
            m=fusion.midranks(individual[uid,mid])
            lexical={t:1-i/cap for i,t in enumerate(inv["lexical"][mid])}
            interface={t:int(bool(desc[t]&interfaces[file])) for t in ts}
            f={t:votes[uid,file][t]+interface[t] for t in ts}
            for name in names:
                def score(t):
                    if name=="joint_without_drift":
                        return (-(f[t]+(m[t]+affinity[t])/2),key("filter/"+t))
                    if name=="delta_text_parent":
                        return (-drift[t],-interface[t],-lexical.get(t,0),-affinity[t],key("filter/"+t))
                    if name=="delta_text": base=lexical.get(t,0)
                    elif name=="delta_file": base=f[t]
                    elif name=="delta_individual": base=4*m[t]+interface[t]
                    else:
                        # One equivalent pairwise vote for a reliable parent
                        # sensitivity or individual signal. The shared file
                        # rank supplies the remaining four votes.
                        base=f[t]+(m[t]+affinity[t])/2
                    if name=="delta_hybrid_soft":
                        return (-(base+2*drift[t]),key("filter/"+t))
                    return (-drift[t],-base,key("filter/"+t))
                arms[name][mid]=sorted(ts,key=score)[:cap]
        plans[uid]=arms
    assert all(sum(len(set(t)) for r in plans.values() for t in r[a].values())==14038 for a in names)
    frozen(fusion.OUT/"schedules.json",plans)
    full.ev.save_bundle(Path(__file__).with_name("pristine-original-receipts.json.gz"),original_runs)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=("sol","qwen8"))
    ap.add_argument("--controls",action="store_true")
    args=ap.parse_args()
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    fusion.OUT=full.WORK/("pristine-delta-"+args.model)
    if args.controls: fusion.OUT=fusion.OUT/"controls"
    fusion.OUT.mkdir(parents=True,exist_ok=True)
    orders(args.model,args.controls)
    fusion.run()
    fusion.score(result_stem=args.model+"-pristine-delta"+("-controls" if args.controls else ""))
