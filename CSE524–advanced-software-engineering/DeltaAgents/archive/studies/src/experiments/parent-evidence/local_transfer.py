"""Allow one budget substitution per paid witness, using local two-axis evidence."""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import online_budget as online
from behavior_neighbors import features
from paired_review import full,fusion,study,read,frozen,key
from cohort_data import save


def posterior(prior, weighted_success, mass, ceiling):
    weight=np.minimum(mass,ceiling)
    return weight*np.divide(weighted_success,mass,out=np.zeros_like(prior),where=mass>0),weight


def run_case(job):
    c,root,source,arm,inv,base,grades=job
    uid=c["post"]; dest=root/arm/(uid+".json")
    if dest.exists():return
    tick=monotonic()
    trace=source/"trace"/uid
    seed=read(trace/"seed-order.json")
    first=read(trace/"seed-observations.json")
    orig=first["original"]
    ts=sorted(inv["tests"]);ids=sorted(seed); idx={t:j for j,t in enumerate(ts)}
    pth=Path(c["path"]);p=read(pth/"plan.json")
    sides=[full.parent_reference(pth/d,read(pth/d/"pre.json"))[0] for d in ("initial","repeat")]
    parent=full.agree(*sides,"pre")[0]
    known=np.zeros((len(ids),len(ts))); witness=np.zeros_like(known)
    util=np.zeros_like(known);prior=np.zeros_like(known);kill=np.zeros_like(known,dtype=np.int8)
    changed=np.zeros_like(known); current_kill=np.zeros_like(known)
    clean=read(full.WORK/"pristine-originals"/(uid+".json"))["observed"]
    for i,mid in enumerate(ids):
        old=parent["mutants"][mid]["outcomes"]
        for j,t in enumerate(ts):
            oldkill=-1 if old.get(t) is None else int(old[t]!=parent["original"][t])
            kill[i,j]=oldkill
            new=first["mutants"][mid]["outcomes"].get(t)
            if new is None or orig.get(t) is None or oldkill==-1:continue
            assert t in seed[mid]
            known[i,j]=1
            newkill=new!=orig[t]
            if clean[t]!=orig[t]:raise ValueError("Pristine execution disagreed")
            changed[i,j]=float(new!=old[t])
            current_kill[i,j]=float(newkill)
            witness[i,j]=float(newkill and new!=old[t])
            util[i,j]=witness[i,j]+.5*float(newkill!=oldkill)
    for i,mid in enumerate(ids):
        cap=len(base[mid]); pos={t:1-k/cap for k,t in enumerate(base[mid])}
        # A deferred arm requests mutant grades only after proving a witness.
        m=fusion.midranks(grades[mid]) if witness[i].any() else {}
        prior[i]=[(.25+(m.get(t,.5)+pos.get(t,0))/2)/4 for t in ts]
    xm=online.similarities(ids,inv["selected"],{m["id"]:m for m in p["candidates"]},parent,ts)
    xt=cosine_similarity(DictVectorizer().fit_transform([features(study.describe(p,study.repo_for(c),t)) for t in ts]))**4
    np.fill_diagonal(xt,0)
    ref=np.array([parent["original"][t] for t in ts])
    xt=xt*(1+(ref[:,None]==ref).astype(float))/2
    # One signal transfers along the mutant axis, one along the test-input
    # axis, and one along both. Limit the latter's effective sample size.
    py=xm@util; pn=xm@known
    pred=prior.copy()+py
    mass=1+pn
    for i in range(len(ids)):
        local=xt*(1+((kill[i,:,None]==kill[i])&(kill[i]>=0)).astype(float))/2
        y,n=posterior(prior[i],util[i]@local,known[i]@local,3)
        pred[i]+=y; mass[i]+=n
        y,n=posterior(prior[i],py[i]@local,pn[i]@local,2)
        pred[i]+=y; mass[i]+=n
    score=pred/mass
    if arm in ("joint_utility","both_improve"):
        pw,pflip=transition_probabilities(ids,ts,parent,clean,known,changed,current_kill,kill,xm,xt,prior)
        score=pw+pflip
    suffix={}
    for i,mid in enumerate(ids):
        start=set(seed[mid]); orig_order=base[mid]; remaining=[t for t in orig_order if t not in start]
        confirmed=int(witness[i].sum())
        if confirmed:
            if arm=="earned_swaps":
                limit=min(confirmed,math.ceil(len(remaining)/2))
            else:
                limit=math.ceil(len(remaining)/2)
            # Compare expected utility directly, protecting the higher ranked
            # half of the remaining file choices before pairing alternatives.
            protected=remaining[:-math.ceil(len(remaining)/2)] if remaining else []
            inc=sorted(remaining[len(protected):],key=lambda t:(score[i,idx[t]],-orig_order.index(t)))
            outside=sorted(set(ts)-set(orig_order),key=lambda t:(-score[i,idx[t]],key("transfer/"+t)))
            changes={}
            if arm=="both_improve":
                # Pareto filter each proposed swap on the two software outcomes.
                available=set(inc)
                for b in outside:
                    eligible=[a for a in available if pw[i,idx[b]]>=pw[i,idx[a]]
                              and pflip[i,idx[b]]>=pflip[i,idx[a]]]
                    if eligible:
                        a=min(eligible,key=lambda t:(score[i,idx[t]],key("transfer/"+t)))
                        if score[i,idx[b]]>score[i,idx[a]]+.05:
                            changes[a]=b
                            available.remove(a)
                    if len(changes)==limit:break
            else:
                for a,b in zip(inc[:limit],outside[:limit]):
                    if score[i,idx[b]]<=score[i,idx[a]]+.05:break
                    changes[a]=b
            remaining=[changes.get(t,t) for t in remaining]
        suffix[mid]=remaining
        assert len(start|set(remaining))==len(orig_order) and not start.intersection(remaining)
        assert confirmed or start|set(remaining)==set(orig_order)
    order_dir=root/"orders"/arm
    order_dir.mkdir(parents=True,exist_ok=True)
    frozen(order_dir/(uid+".json"),suffix)
    original=dict(orig)
    tail=online.observe(p,c,suffix,original)
    merged={mid:{"outcomes":dict(first["mutants"][mid]["outcomes"],**tail[mid]["outcomes"])} for mid in ids}
    save(dest,{arm:dict(tests={m:seed[m]+suffix[m] for m in ids},mutants=merged,
                        original=original,wall_seconds=first["seconds"]+monotonic()-tick)})
    print(arm,c["case"],flush=True)


def transition_probabilities(ids,ts,parent,clean,known,changed,current,kill,km,kt,prior):
    # If the mutant's raw output stays the same, the new kill status is
    # determined by comparing that OLD output to the NEW pristine program.
    # If its output changes, estimate killing conditional on that change.
    drift=np.array([clean.get(t) is not None and clean[t]!=parent["original"][t] for t in ts])
    state=kill+3*drift
    def estimate(n,y,start):
        pooled_y=km@y+y@kt
        pooled_n=km@n+n@kt
        num=start+pooled_y
        den=1.+pooled_n
        for v in np.unique(state):
            match=(state==v)
            # Additional evidence borrows only from the same old kill/drift
            # stratum and can travel over both related inputs and sites.
            count=km@(n*match)@kt
            success=km@(y*match)@kt
            weight=np.minimum(count,3)
            num+=match*weight*np.divide(success,count,out=np.zeros_like(prior),where=count>0)
            den+=match*weight
        return num/den
    pchange=estimate(known,changed,np.minimum(.95,prior+.5*drift))
    pkill=estimate(changed,changed*current,.25+.45*(kill==1)+prior/2)
    stale_flip=np.zeros_like(known)
    for i,mid in enumerate(ids):
        previous=parent["mutants"][mid]["outcomes"]
        for j,t in enumerate(ts):
            if kill[i,j]>=0 and clean.get(t) is not None:
                stale_flip[i,j]=((previous[t]!=clean[t])!=bool(kill[i,j]))
    pflip=(1-pchange)*stale_flip+pchange*np.where(kill==1,1-pkill,pkill)
    return pchange*pkill,pflip


def run(model,anchor,transition=False):
    info,_,ind=online.load_priors(model)
    base_anchor="file" if anchor=="deferred" else anchor
    source=full.WORK/("guard-"+model+"-"+base_anchor)
    static=full.WORK/("pristine-delta-"+model)
    if anchor=="text": static=static/"controls"
    old=read(static/"schedules.json")
    name={"pristine":"delta_hybrid","deferred":"delta_file","file":"delta_file","text":"delta_text_parent","individual":"delta_individual"}[anchor]
    family="transition-repair" if transition else "local-transfer"
    root=full.WORK/(("transition-" if transition else "transfer-")+model+"-"+anchor)
    arms=("joint_utility","both_improve") if transition else ("earned_swaps","bounded_swaps")
    for a in arms:(root/a).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    jobs=[]
    for c in study.cases():
        uid=c["post"]
        grades={mid:ind[uid,mid] for mid in info[uid]["selected"]}
        if anchor in ("text","file"): grades={m:dict.fromkeys(info[uid]["tests"],0) for m in grades}
        for arm in arms:jobs.append((c,root,source,arm,info[uid],old[uid][name],grades))
    with ProcessPoolExecutor(max_workers=8) as pool:list(pool.map(run_case,jobs))
    schedules={c["post"]:{a:read(root/a/(c["post"]+".json"))[a]["tests"] for a in arms} for c in study.cases()}
    assert all(sum(len(set(t)) for row in schedules.values() for t in row[a].values())==14038 for a in arms)
    frozen(root/"schedules.json",schedules)
    fusion.OUT=root
    fusion.score(result_stem=model+"-"+family+"-"+anchor)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=("sol","qwen8"))
    ap.add_argument("anchor",choices=("pristine","deferred","file","individual","text"))
    ap.add_argument("--transition",action="store_true")
    a=ap.parse_args();run(a.model,a.anchor,a.transition)
