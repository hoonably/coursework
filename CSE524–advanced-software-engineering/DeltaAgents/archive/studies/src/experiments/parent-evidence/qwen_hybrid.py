"""Budget-matched Qwen fusion, including static-only and Qwen-only controls."""
import argparse
import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import full_native as full
from blind_order import key
from cohort_data import read, save

study = full.study
OUT = full.WORK / "qwen-fusion"
OUT.mkdir(exist_ok=True)
ARMS = ("qwen_only_fusion", "static_only_fusion", "hybrid")


def static_order(overlap, retrieval, cap):
    # Equal-weight reciprocal ranks. Only the top-budget portion of each
    # static order participates; the smoothing constant scales with budget.
    ranks = Counter()
    for order in (overlap, retrieval):
        for rank, test in enumerate(order, 1):
            ranks[test] += 1 / (cap + rank)
    return sorted(ranks, key=lambda t: (-ranks[t], key("filter/" + t)))


def midranks(scores):
    # A tied grade receives the same percentile on both models' scales.
    frequencies = Counter(scores.values())
    n = len(scores)
    below = 0
    percentile = {}
    for grade, count in sorted(frequencies.items()):
        percentile[grade] = (below + (count-1)/2) / max(n-1, 1)
        below += count
    return {t:percentile[g] for t,g in scores.items()}


def prepare(*, marginal=False):
    inventory = read(study.WORK/"inputs.json")
    archived = full.ev.read_gzip(study.REPORT/"model-grades.json.gz")["qwen8"]["rows"]
    file_answers = {r["key"]:r["answer"]["grades"] for r in archived}
    batches = read(full.OUT/"mapping.json")
    qwork, _, _ = full.model_paths("qwen8")
    mutant_scores = {}
    for r in full.jsonl(qwork/"answers.jsonl"):
        uid, mid, tests = batches[r["key"]]
        mutant_scores.setdefault((uid,mid),{}).update(zip(tests,map(int,r["answer"]["grades"]),strict=True))
    plans = {}
    for c in study.cases():
        uid = c["post"]
        info = inventory[uid]
        tests = info["tests"]
        cap = math.ceil(len(tests)/4)
        plan = read(Path(c["path"])/"plan.json")
        ir = full.matched.retrieval(plan,study.repo_for(c),tests,info["selected"])
        grades = {}
        for job,(file,ts) in info["jobs"].items():
            grades.setdefault(file,{}).update(zip(ts,map(int,file_answers[job]),strict=True))
        arm_names = ("static_file", "static_mutant") if marginal else ARMS
        arms = {a:{} for a in arm_names}
        for mid,file in info["selected"].items():
            static = static_order(info["lexical"][mid],ir[mid],cap)
            f = midranks(grades[file])
            m = midranks(mutant_scores[uid,mid])
            assert set(f)==set(m)==set(tests)
            # Separate the evidence sources: static text matching determines
            # the first 3/4; model fusion supplies overlooked behavior.
            neural = sorted(tests,key=lambda t:(-f[t]-m[t],key("filter/"+t)))
            prefix = static[:cap - math.ceil(cap/4)]
            occupied = set(prefix)
            def fill(order):
                return prefix + [t for t in order if t not in occupied][:cap-len(prefix)]
            if marginal:
                solo = [sorted(tests,key=lambda t:(-scores[t],key("filter/"+t))) for scores in (f,m)]
                orders = [fill(order) for order in solo]
            else:
                orders = [neural[:cap], static[:cap], fill(neural)]
            for arm,chosen in zip(arm_names, orders, strict=True):
                assert len(set(chosen))==cap
                arms[arm][mid] = chosen
        plans[uid] = arms
    for arm in arm_names:
        assert sum(len(r[arm]) for r in plans.values())==349
        assert sum(len(ts) for r in plans.values() for ts in r[arm].values())==14038
    path = OUT/("marginal.json" if marginal else "schedules.json")
    if path.exists() and read(path)!=plans:
        raise ValueError("Changed preregistered schedules")
    save(path,plans)
    print(study.digest(plans),flush=True)


def run(*, marginal=False):
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    plans = read(OUT/("marginal.json" if marginal else "schedules.json"))
    # Unique directories per arm permit concurrent independent builds.
    jobs = [(c,{arm:plans[c["post"]][arm]},str(OUT/arm)) for c in study.cases() for arm in plans[c["post"]]]
    with ProcessPoolExecutor(max_workers=10) as pool:
        list(pool.map(full.ev.run_one,jobs))


def score(*, marginal=False, result_stem=None):
    plans=read(OUT/("marginal.json" if marginal else "schedules.json"))
    arms=list(next(iter(plans.values())))
    by_commit={}
    discrepancies=[]
    totals={a:Counter() for a in arms}
    receipts={}
    for c in study.cases():
        uid=c["post"]
        _,_,pre,post,_=full.matched.proposal.references(c)
        by_commit[uid]={}
        receipts[uid]={}
        for arm in arms:
            run=read(OUT/arm/(uid+".json"))[arm]
            ts=plans[uid][arm]
            assert ts==run["tests"]
            obs=full.ev.compact_observation(run)
            row=full.ev.score_case(pre,post,ts,obs)
            if row!=full.ev.score_case(pre,post,ts):
                discrepancies.append([uid,arm])
            row["native_sum_seconds"]=run["wall_seconds"]
            by_commit[uid][arm]=row
            totals[arm].update(row)
            receipts[uid][arm]=dict(schedule=ts,observations=obs)
    for arm,row in totals.items():
        pos=[v[arm] for v in by_commit.values() if v[arm]["witness_pairs"]]
        row["mean_commit_recall"]=sum(v["observed_witness_pairs"]/v["witness_pairs"] for v in pos)/len(pos)
    result=dict(totals=totals,commits=by_commit,discrepancies=discrepancies,schedule_sha256=study.digest(plans))
    stem = result_stem or ("qwen-hybrid-marginal" if marginal else "qwen-hybrid")
    save(Path(__file__).with_name(stem+"-result.json"),result)
    full.ev.save_bundle(Path(__file__).with_name(stem+"-native.json.gz"),receipts)
    print(totals,discrepancies,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare","run","score"))
    parser.add_argument("--marginal",action="store_true")
    args=parser.parse_args()
    globals()[args.stage](marginal=args.marginal)
