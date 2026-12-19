"""Spend the fixed test budget in three rounds; learn only from paid observations."""
import argparse
import gzip
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from behavior_neighbors import features
from paired_review import full, fusion, study, frozen, key, read
from cohort_data import save
from core_suite import CoreSuite
from java_suite import JavaSuite


def load_priors(model):
    info=read(study.WORK/"inputs.json")
    batches=read(full.OUT/"mapping.json")
    records=full.jsonl(full.model_paths(model)[0]/"answers.jsonl")
    individual={}
    for r in records:
        uid,mid,tests=batches[r["key"]]
        individual.setdefault((uid,mid),{}).update(zip(tests,map(int,r["answer"]["grades"]),strict=True))
    archive=full.ev.read_gzip(study.REPORT/"model-grades.json.gz")[model]["rows"]
    answers={r["key"]: r["answer"]["grades"] for r in archive}
    shared={}
    for uid,inv in info.items():
        for tag,(file,ts) in inv["jobs"].items():
            shared.setdefault((uid,file),{}).update(zip(ts,map(int,answers[tag]),strict=True))
    return info,shared,individual


def similarities(ids, file_map, mutants, parent, ts):
    # Parent kill profiles provide mutant similarity. Treat two empty profiles
    # as uninformative and allow borrowing only within the same changed file.
    kills=[]
    for mid in ids:
        old=parent["mutants"][mid]["outcomes"]
        kills.append({t for t in ts if old.get(t) is not None and old[t]!=parent["original"][t]})
    weights=np.zeros((len(ids),len(ids)))
    for i,a in enumerate(ids):
        for j,b in enumerate(ids):
            if i!=j and file_map[a]==file_map[b]:
                union=kills[i]|kills[j]
                jac=len(kills[i]&kills[j])/len(union) if union else 0
                weights[i,j]=(1+jac)*(1+int(mutants[a]["function"]==mutants[b]["function"]))/4
    return weights


def observe(p, c, schedule, orig):
    rows={r["id"]:r for r in p["candidates"]}
    backend=CoreSuite if p["language"]=="C" else JavaSuite
    fresh=set().union(*map(set,schedule.values()))-orig.keys()
    observed={}
    with TemporaryDirectory() as folder:
        runner=backend(p,study.repo_for(c),"post",Path(folder))
        try:
            if fresh:
                new=runner.observe(tests=fresh)
                if set(new)-fresh: raise ValueError("Unscheduled original")
                orig.update({t:new.get(t) for t in fresh})
            for mid,ts in schedule.items():
                out={}
                if ts:
                    try:
                        out=runner.observe(rows[mid],set(ts))
                    except (RuntimeError,subprocess.SubprocessError) as exc:
                        # Existing benchmark treats an unbuildable mutant as unknown.
                        observed[mid]={"outcomes":{},"error":str(exc)[-900:]}
                        continue
                assert not (set(out)-set(ts))
                observed[mid]={"outcomes":out}
        finally:
            if isinstance(runner,CoreSuite): runner.close()
    return observed


def plan_next(prior, utility, known, similar_m, similar_t, delta, access):
    # Predict utility from other mutants on the same test and from nearby
    # tests on this mutant. Cap the influence of correlated input neighbors.
    w=known.astype(float)
    if access=="static":
        return prior
    peer_n=similar_m@w
    peer_y=similar_m@utility
    near_n=w@similar_t
    near_y=utility@similar_t
    scale=np.minimum(1, np.divide(3,near_n,out=np.ones_like(near_n),where=near_n>0))
    # A changed baseline observation is a possible, not sufficient, trigger.
    # Its contribution is intentionally weaker than one witnessed outcome.
    return (prior + peer_y + near_y*scale + .25*delta)/(1+peer_n+near_n*scale)


def case_run(job):
    c,arm,inv,fg,mg,out = job
    uid=c["post"]
    destination=out/arm/(uid+".json")
    if destination.exists(): return
    started=time.monotonic()
    base=Path(c["path"]); p=read(base/"plan.json")
    ts=sorted(inv["tests"]); ids=sorted(inv["selected"])
    idx={t:i for i,t in enumerate(ts)}
    cap=math.ceil(len(ts)/4)
    sides=[full.parent_reference(base/d, read(base/d/"pre.json"))[0] for d in ("initial","repeat")]
    parent=full.agree(*sides,"pre")[0]
    feats=DictVectorizer().fit_transform([features(study.describe(p,study.repo_for(c),t)) for t in ts])
    similar_t=cosine_similarity(feats)**4
    np.fill_diagonal(similar_t,0)
    similar_m=similarities(ids,inv["selected"],{m["id"]:m for m in p["candidates"]},parent,ts)
    prior=np.zeros((len(ids),len(ts)))
    for i,mid in enumerate(ids):
        lexical=inv["lexical"][mid]
        rank={t:1-r/len(lexical) for r,t in enumerate(lexical)}
        f=fusion.midranks(fg[inv["selected"][mid]])
        m=fusion.midranks(mg[mid])
        for j,t in enumerate(ts):
            # One pseudo-observation encodes the initial semantic preference.
            text=rank.get(t,0)
            if arm=="adaptive_text":
                anchor=text
            elif arm=="adaptive_file":
                anchor=(3*f[t]+text)/4
            elif arm=="adaptive_individual":
                anchor=(3*m[t]+text)/4
            else:
                anchor=(2*f[t]+m[t]+text)/4
            prior[i,j]=(.25+anchor)/4
    scores=prior
    used=np.zeros_like(prior,dtype=bool)
    known=used.copy()
    utility=np.zeros_like(prior)
    orig={}
    total={mid:{"outcomes":{}} for mid in ids}
    schedules={mid:[] for mid in ids}
    rounds=[]
    for stage,target in enumerate((math.ceil(cap/4),math.ceil(cap/2),cap)):
        schedule={}
        for i,mid in enumerate(ids):
            n=target-int(used[i].sum())
            candidates=[j for j in range(len(ts)) if not used[i,j]]
            candidates.sort(key=lambda j:(-scores[i,j],key("online/order/"+uid+mid+ts[j])))
            if stage==0:
                fixed=candidates[:n//2]
                remaining=sorted(candidates[n//2:],key=lambda j:key("online/explore/"+uid+mid+ts[j]))
                chosen=fixed+remaining[:n-len(fixed)]
            else:
                chosen=candidates[:n]
            assert not any(used[i,j] for j in chosen)
            used[i,chosen]=True
            schedule[mid]=[ts[j] for j in chosen]
            schedules[mid].extend(schedule[mid])
        # Persist each full schedule BEFORE executing any pair in its round.
        frozen(out/"stages"/arm/uid/f"order-{stage}.json",schedule)
        obs=observe(p,c,schedule,orig)
        for i,mid in enumerate(ids):
            old=parent["mutants"][mid]["outcomes"]
            for t,new in obs[mid]["outcomes"].items():
                total[mid]["outcomes"][t]=new
                if None in (new,old.get(t),orig.get(t),parent["original"].get(t)): continue
                j=idx[t]
                known[i,j]=True
                newkill=new!=orig[t]
                witness=newkill and new!=old[t]
                flip=newkill!=(old[t]!=parent["original"][t])
                utility[i,j]=1 if witness else .5 if flip else 0
        rounds.append(dict(tests=schedule,observed=obs))
        delta=np.array([int(orig.get(t) is not None and orig[t]!=parent["original"].get(t)) for t in ts])
        scores=plan_next(prior,utility,known,similar_m,similar_t,delta,"static" if arm=="static_prior" else "adaptive")
    assert np.all(used.sum(axis=1)==cap)
    clock=time.monotonic()-started
    # Preserve individual rounds as a replay/audit trail, including build errors.
    full.ev.save_bundle(out/"stages"/arm/uid/"rounds.json.gz",dict(rounds=rounds,original=orig))
    save(destination,{arm:dict(tests=schedules,mutants=total,original=orig,wall_seconds=clock)})
    print(arm,c["project"],c["case"],flush=True)


def main(model,arms):
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    info,shared,individual=load_priors(model)
    out=full.WORK/("online-budget-"+model)
    jobs=[]
    for c in study.cases():
        uid=c["post"]; inv=info[uid]
        for arm in arms:
            (out/"stages"/arm/uid).mkdir(parents=True,exist_ok=True)
            (out/arm).mkdir(parents=True,exist_ok=True)
            jobs.append((c,arm,inv,{f:shared[uid,f] for f in set(inv["selected"].values())},
                         {m:individual[uid,m] for m in inv["selected"]},out))
    with ProcessPoolExecutor(max_workers=10) as pool:
        list(pool.map(case_run,jobs))
    plans={c["post"]:{arm:read(out/arm/(c["post"]+".json"))[arm]["tests"] for arm in arms} for c in study.cases()}
    for arm in arms:
        assert sum(len(set(ts)) for row in plans.values() for ts in row[arm].values())==14038
    save(out/"schedules.json",plans)
    fusion.OUT=out
    fusion.score(result_stem=model+"-online-budget")
    # The baseline binary may be run once per distinct test. Its results become
    # visible to the planner only once some mutant schedules that test.
    trails={}
    for c in study.cases():
        uid=c["post"]; trails[uid]={}
        for arm in arms:
            root=out/"stages"/arm/uid
            with gzip.open(root/"rounds.json.gz","rt") as f:
                evidence=json.load(f)
            seen={mid:set() for mid in plans[uid][arm]}
            for i,step in enumerate(evidence["rounds"]):
                assert step["tests"]==read(root/f"order-{i}.json")
                assert set(step["tests"])==set(seen)==set(step["observed"])
                for mid,ts in step["tests"].items():
                    assert seen[mid].isdisjoint(ts)
                    assert set(step["observed"][mid]["outcomes"])<=set(ts)
                    seen[mid].update(ts)
            assert all(seen[mid]==set(ts) for mid,ts in plans[uid][arm].items())
            assert set(evidence["original"])==set.union(*seen.values())
            trails[uid][arm]=evidence
    full.ev.save_bundle(Path(__file__).with_name(model+"-online-budget-rounds.json.gz"),trails)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=("qwen8","sol"))
    a=ap.parse_args()
    main(a.model,["adaptive_hybrid","adaptive_file","adaptive_individual","adaptive_text","static_prior"])
