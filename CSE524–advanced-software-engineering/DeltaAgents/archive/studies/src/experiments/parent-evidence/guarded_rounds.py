"""Update a guarded test schedule after each paid round until its budget is spent."""
import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from behavior_neighbors import features
from paired_review import full,fusion,study,key,read,frozen
from cohort_data import save
import online_budget as online


def evidence(prior,known,utility,km,kt,transition):
    # Independent borrowing along three axes: the same test on similar sites,
    # related inputs on the same site, and pairs with the same parent kill
    # state and pristine program drift. No new mutant outcome is visible
    # before its own paid round is committed.
    denom=1+km@known
    num=prior+km@utility
    for i in range(len(prior)):
        loc=kt*(1+(transition[i,:,None]==transition[i]).astype(float))/2
        mass=known[i]@loc
        factor=np.minimum(1,np.divide(3,mass,out=np.ones_like(mass),where=mass>0))
        num[i]+=(utility[i]@loc)*factor
        denom[i]+=mass*factor
        for state in np.unique(transition[i]):
            ix=transition[i]==state
            count=known[i,ix].sum()
            if count:
                w=min(1.,count/4)
                num[i,ix]+=w*utility[i,ix].sum()/count
                denom[i,ix]+=w
    return num/denom


def worker(job):
    c,inv,base,grades,arm,root=job
    uid=c["post"]; target=root/arm/(uid+".json")
    if target.exists():return
    start=monotonic()
    pth=Path(c["path"]);p=read(pth/"plan.json"); ts=sorted(inv["tests"]); ids=sorted(base)
    cap=math.ceil(len(ts)/4)
    ix={t:j for j,t in enumerate(ts)}
    parent=full.agree(*(full.parent_reference(pth/d,read(pth/d/"pre.json"))[0] for d in ("initial","repeat")),"pre")[0]
    clean=read(full.WORK/"pristine-originals"/(uid+".json"))["observed"]
    kt=cosine_similarity(DictVectorizer().fit_transform([features(study.describe(p,study.repo_for(c),t)) for t in ts]))**4
    np.fill_diagonal(kt,0)
    km=online.similarities(ids,inv["selected"],{m["id"]:m for m in p["candidates"]},parent,ts)
    shape=(len(ids),len(ts))
    known=np.zeros(shape); utility=np.zeros(shape); hits=np.zeros(shape)
    transition=np.zeros(shape,dtype=np.int8)
    used={m:[] for m in ids};obs={m:{"outcomes":{}} for m in ids}
    orig={}
    trace={}
    for round_id,k in enumerate((math.ceil(cap/4),math.ceil(cap/2),cap)):
        prior=np.zeros(shape)
        schedule={}
        for i,mid in enumerate(ids):
            confirmed=hits[i].any()
            g=fusion.midranks(grades[mid]) if confirmed else {}
            pos={t:1-j/cap for j,t in enumerate(base[mid])}
            old=parent["mutants"][mid]["outcomes"]
            for j,t in enumerate(ts):
                prior[i,j]=(.25+(pos.get(t,0)+g.get(t,.5))/2)/4
                parent_kill=-1 if old.get(t) is None else int(old[t]!=parent["original"][t])
                drift=int(clean.get(t) is not None and clean[t]!=parent["original"][t])
                transition[i,j]=3*drift+parent_kill
        score=evidence(prior,known,utility,km,kt,transition)
        for i,mid in enumerate(ids):
            n=k-len(used[mid]); seen=set(used[mid])
            # Each unconfirmed mutant draws exclusively from its original
            # schedule. The stable shuffle spreads the first wave over tests.
            pending=[t for t in base[mid] if t not in seen]
            if not hits[i].any():
                if round_id<2:
                    pending.sort(key=lambda t:key("round-seed/"+uid+mid+t))
                assert len(pending)>=n
                chosen=pending[:n]
            else:
                # Preserve half of this wave's slots for the original schedule.
                # A sufficiently supported challenger may take a remaining slot.
                locked=pending[:min(len(pending),n//2)]
                available=set(ts)-seen-set(locked)
                base_set=set(base[mid])
                order=sorted(available,key=lambda t:(-score[i,ix[t]]-.05*(t in base_set),
                            t not in base_set,-grades[mid][t],key("round/order/"+t)))
                chosen=locked+order[:n-len(locked)]
            assert not seen.intersection(chosen)
            schedule[mid]=chosen
            used[mid]+=chosen
        d=root/"trace"/arm/uid;d.mkdir(parents=True,exist_ok=True)
        frozen(d/f"order-{round_id}.json",schedule)
        outcome=online.observe(p,c,schedule,orig)
        for i,mid in enumerate(ids):
            old=parent["mutants"][mid]["outcomes"]
            obs[mid]["outcomes"].update(outcome[mid]["outcomes"])
            for t,v in outcome[mid]["outcomes"].items():
                if None in (v,old.get(t),orig.get(t),clean.get(t)):continue
                if orig[t]!=clean[t]:raise ValueError("Pristine changed on repetition")
                j=ix[t]; known[i,j]=1
                killed=v!=orig[t]
                hits[i,j]=float(killed and v!=old[t])
                flip=float(killed!=(old[t]!=parent["original"][t]))
                utility[i,j]=hits[i,j]+(1.0 if arm=="balanced_events" else .5)*flip
        trace[round_id]=dict(tests=schedule,outcomes=outcome)
    for i,mid in enumerate(ids):
        assert len(set(used[mid]))==cap
        assert hits[i].any() or set(used[mid])==set(base[mid])
    full.ev.save_bundle(root/"trace"/arm/uid/"observations.json.gz",dict(rounds=trace,original=orig))
    save(target,{arm:dict(tests=used,mutants=obs,original=orig,wall_seconds=monotonic()-start)})
    print(arm,c["case"],flush=True)


def audit(model,anchor):
    """Replay budget boundaries and validate paid witnesses against the evaluation reference."""
    root=full.WORK/("guarded-rounds-"+model+"-"+anchor)
    aroot=full.WORK/("pristine-delta-"+model)
    if anchor=="text": aroot=aroot/"controls"
    base_name={"pristine":"delta_hybrid","deferred":"delta_file","file":"delta_file","individual":"delta_individual","text":"delta_text_parent"}[anchor]
    bases=read(aroot/"schedules.json")
    trails={};summary={}
    for c in study.cases():
        uid=c["post"];trails[uid]={};summary[uid]={}
        _,_,pre,post,_=full.matched.proposal.references(c)
        for a in ("balanced_events","witness_weighted"):
            path=root/"trace"/a/uid
            data=full.ev.read_gzip(path/"observations.json.gz");trails[uid][a]=data
            orig=data["original"];base=bases[uid][base_name]
            used={mid:set() for mid in base};unlocked=set();swaps=0;unverified=0
            by_round=[]
            for k in ("0","1","2"):
                record=data["rounds"][k];order=record["tests"]
                assert order==read(path/("order-"+k+".json"))
                assert set(order)==set(base)==set(record["outcomes"])
                for mid,ts in order.items():
                    assert used[mid].isdisjoint(ts)
                    if mid not in unlocked:assert set(ts)<=set(base[mid])
                    used[mid].update(ts)
                    obs=record["outcomes"][mid]["outcomes"]
                    assert set(obs)<=set(ts)
                    for t,x in obs.items():
                        old=pre["mutants"][mid]["outcomes"].get(t)
                        if None in (x,old,orig.get(t)) or x in (old,orig[t]):continue
                        unlocked.add(mid)
                        unverified+=int(x!=post["mutants"][mid]["outcomes"].get(t) or orig[t]!=post["original"].get(t))
                by_round.append(len(unlocked))
            swaps=sum(len(u-set(base[mid])) for mid,u in used.items())
            assert all(len(u)==len(base[mid]) for mid,u in used.items())
            assert set(orig)==set.union(*used.values())
            summary[uid][a]=dict(substitutions=swaps,unlocked_after_round=by_round,unverified_events=unverified,
                                 scheduled=sum(map(len,used.values())),pristine_tests=len(orig))
    stem=model+"-guarded-rounds-"+anchor
    full.ev.save_bundle(Path(__file__).with_name(stem+"-rounds.json.gz"),trails)
    save(Path(__file__).with_name(stem+"-audit.json"),summary)


def run(model,anchor):
    info,_,ind=online.load_priors(model)
    path=full.WORK/("pristine-delta-"+model)
    if anchor=="text":path=path/"controls"
    baselines=read(path/"schedules.json")
    name={"pristine":"delta_hybrid","deferred":"delta_file","file":"delta_file","individual":"delta_individual","text":"delta_text_parent"}[anchor]
    root=full.WORK/("guarded-rounds-"+model+"-"+anchor)
    arms=("balanced_events","witness_weighted")
    for a in arms:(root/a).mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    jobs=[]
    for c in study.cases():
        uid=c["post"];m={mid:ind[uid,mid] for mid in info[uid]["selected"]}
        if anchor in ("file","text"):m={mid:dict.fromkeys(info[uid]["tests"],0) for mid in m}
        for arm in arms:jobs.append((c,info[uid],baselines[uid][name],m,arm,root))
    with ProcessPoolExecutor(max_workers=8) as pool:list(pool.map(worker,jobs))
    plans={c["post"]:{a:read(root/a/(c["post"]+".json"))[a]["tests"] for a in arms} for c in study.cases()}
    assert all(sum(len(set(ts)) for row in plans.values() for ts in row[a].values())==14038 for a in arms)
    frozen(root/"schedules.json",plans)
    fusion.OUT=root
    fusion.score(result_stem=model+"-guarded-rounds-"+anchor)
    audit(model,anchor)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=("qwen8","sol"))
    ap.add_argument("anchor",choices=("pristine","deferred","file","individual","text"))
    ap.add_argument("--audit-only",action="store_true")
    a=ap.parse_args()
    if a.audit_only: audit(a.model,a.anchor)
    else: run(a.model,a.anchor)
