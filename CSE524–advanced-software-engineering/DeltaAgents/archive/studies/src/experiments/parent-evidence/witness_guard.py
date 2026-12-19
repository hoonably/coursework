"""Preserve mutant detection while spending a witnessed mutant's remaining budget adaptively."""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import online_budget as online
from paired_review import full,fusion,study,read,frozen,key
from behavior_neighbors import features
from cohort_data import save


def run_case(job):
    c,inv,base,mg,root,arms=job
    uid=c["post"]; work=Path(c["path"])
    mids=sorted(base); ts=sorted(inv["tests"])
    lookup={t:j for j,t in enumerate(ts)}
    cap=math.ceil(len(ts)/4)
    assert all(len(set(s))==cap for s in base.values())
    directory=root/"trace"/uid
    directory.mkdir(parents=True,exist_ok=True)
    if all((root/a/(uid+".json")).exists() for a in arms): return
    start=monotonic()
    p=read(work/"plan.json"); mutants={m["id"]:m for m in p["candidates"]}
    sides=[full.parent_reference(work/d,read(work/d/"pre.json"))[0] for d in ("initial","repeat")]
    parent=full.agree(*sides,"pre")[0]
    num=math.ceil(cap/2)
    seed={mid:sorted(base[mid],key=lambda t:key("guard/seed/"+uid+mid+t))[:num] for mid in mids}
    frozen(directory/"seed-order.json",seed)
    seed_path=directory/"seed-observations.json"
    if not seed_path.exists():
        orig={}
        observed=online.observe(p,c,seed,orig)
        save(seed_path,dict(original=orig,mutants=observed,seconds=monotonic()-start))
    sr=read(seed_path)
    orig=sr["original"]
    known=np.zeros((len(mids),len(ts)),dtype=bool)
    witness=np.zeros_like(known)
    utility=np.zeros_like(known,dtype=float)
    examples=[]
    desc={t:features(study.describe(p,study.repo_for(c),t)) for t in ts}
    similar_t=cosine_similarity(DictVectorizer().fit_transform([desc[t] for t in ts]))**4
    np.fill_diagonal(similar_t,0)
    similar_m=online.similarities(mids,inv["selected"],mutants,parent,ts)
    prior=np.zeros_like(utility)
    for i,mid in enumerate(mids):
        old=parent["mutants"][mid]["outcomes"]
        mpercent=fusion.midranks(mg[mid])
        pos={t:1-j/cap for j,t in enumerate(base[mid])}
        for j,t in enumerate(ts):
            before=parent["original"][t]
            parentkill=old[t]!=before if old.get(t) is not None else None
            d=dict(desc[t],site=mid,operator=mutants[mid]["original"]+"~"+mutants[mid]["replacement"],
                   function=str(mutants[mid]["function"]),test=t,original=str(before),
                   parent_kill=str(parentkill),mutant_grade=mpercent[t],base_score=pos.get(t,0))
            examples.append(d)
            prior[i,j]=(mpercent[t]+pos.get(t,0))/2
            new=sr["mutants"][mid]["outcomes"].get(t)
            if new is None or orig.get(t) is None or parentkill is None: continue
            assert t in seed[mid]
            kill=new!=orig[t]
            known[i,j]=True
            witness[i,j]=kill and new!=old[t]
            flip=kill!=parentkill
            utility[i,j]=float(witness[i,j])+.5*float(flip)
    delta=np.array([float(t in orig and orig[t] is not None and orig[t]!=parent["original"][t]) for t in ts])
    scores={"guard_neighbors":online.plan_next((.25+prior)/4,utility,known,similar_m,similar_t,delta,"adaptive")}
    forest=np.zeros_like(prior)
    if known.any() and witness.any():
        # Each commit trains its own model using only the paid first round.
        x=DictVectorizer(dtype=np.float32).fit_transform(examples)
        model=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=3,max_features=1.0,random_state=41,n_jobs=1)
        model.fit(x[known.ravel()],utility.ravel()[known.ravel()])
        forest=model.predict(x).reshape(known.shape)
    scores["guard_forest"]=forest
    for arm in arms:
        if (root/arm/(uid+".json")).exists(): continue
        tick=monotonic()
        suffix={}
        for i,mid in enumerate(mids):
            occupied=set(seed[mid])
            remaining=[t for t in base[mid] if t not in occupied]
            if witness[i].any():
                # Lock half of the remaining slots; promote a challenger only
                # if its estimated utility exceeds the incumbent's by 0.05.
                width=math.ceil(len(remaining)/2)
                locked=remaining[:-width] if width else remaining
                fringe=remaining[len(locked):]
                allow=set(fringe)
                challengers=[t for t in ts if t not in occupied and t not in locked]
                def priority(t):
                    return (-scores[arm][i,lookup[t]]-.05*(t in allow),t not in allow,
                            -mg[mid][t],key("guard/order/"+t))
                remaining=locked+sorted(challengers,key=priority)[:width]
            suffix[mid]=remaining
            assert not occupied.intersection(remaining) and len(set(remaining)|occupied)==cap
            assert witness[i].any() or set(remaining)|occupied==set(base[mid])
        frozen(directory/(arm+"-order.json"),suffix)
        orig2=dict(orig)
        tail=online.observe(p,c,suffix,orig2)
        joined={m:{"outcomes":dict(sr["mutants"][m]["outcomes"],**tail[m]["outcomes"])} for m in mids}
        save(root/arm/(uid+".json"),{arm:dict(tests={m:seed[m]+suffix[m] for m in mids},
            mutants=joined,original=orig2,wall_seconds=sr["seconds"]+monotonic()-tick)})
    print(c["project"],c["case"],flush=True)


def run(model,anchor):
    info,_,m=online.load_priors(model)
    if anchor=="interface":
        path=full.WORK/("interface-prior" if model=="qwen8" else "interface-prior-sol")/"schedules.json"
        name="interface_parent"
    else:
        base_dir=full.WORK/("pristine-delta-"+model)
        path=base_dir/"schedules.json"
        names={"deferred":"delta_file","pristine":"delta_hybrid","file":"delta_file","individual":"delta_individual","text":"delta_text_parent"}
        if anchor=="text": path=base_dir/"controls"/"schedules.json"
        name=names[anchor]
    base=read(path)
    root=full.WORK/("guard-"+model+"-"+anchor)
    arms=["guard_neighbors","guard_forest"]
    for a in arms: (root/a).mkdir(parents=True,exist_ok=True)
    jobs=[]
    for c in study.cases():
        uid=c["post"]
        individual={mid:m[uid,mid] for mid in info[uid]["selected"]}
        if anchor in ("file","text"):
            individual={mid:dict.fromkeys(info[uid]["tests"],0) for mid in individual}
        if anchor=="deferred":
            shared=full.WORK/("guard-"+model+"-file")/"trace"/uid
            trace=root/"trace"/uid
            trace.mkdir(parents=True,exist_ok=True)
            for filename in ("seed-order.json","seed-observations.json"):
                target=trace/filename
                if not target.exists(): os.link(shared/filename,target)
        jobs.append((c,info[uid],base[uid][name],individual,root,arms))
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    with ProcessPoolExecutor(max_workers=8) as pool: list(pool.map(run_case,jobs))
    schedules={}; traces={}
    for c in study.cases():
        uid=c["post"]
        directory=root/"trace"/uid
        seed=read(directory/"seed-order.json");sr=read(directory/"seed-observations.json")
        assert set(sr["original"])==set.union(*(set(s) for s in seed.values()))
        traces[uid]=dict(seed_order=seed,seed_observations=sr,second={})
        schedules[uid]={}
        for a in arms:
            schedules[uid][a]=read(root/a/(uid+".json"))[a]["tests"]
            suffix=read(directory/(a+"-order.json"))
            traces[uid]["second"][a]=suffix
            for mid,ts in seed.items():
                assert set(sr["mutants"][mid]["outcomes"])<=set(ts)
                assert not set(ts).intersection(suffix[mid])
                assert ts+suffix[mid]==schedules[uid][a][mid]
    assert all(sum(len(set(t)) for row in schedules.values() for t in row[a].values())==14038 for a in arms)
    fusion.OUT=root
    frozen(root/"schedules.json",schedules)
    stem=model+"-witness-guard-"+anchor
    fusion.score(result_stem=stem)
    full.ev.save_bundle(Path(__file__).with_name(stem+"-rounds.json.gz"),traces)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=("qwen8","sol"))
    ap.add_argument("anchor",choices=("interface","pristine","deferred","file","individual","text"))
    a=ap.parse_args()
    run(a.model,a.anchor)
