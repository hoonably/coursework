"""Compare history length and static feature groups under fixed chronological XGBoost."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from evaluate import fit_predict, vector
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
from run_fresh_cli_features import ROOT as FRESH
from sweep_qwen8b_ablation import REPO, STATIC_COLUMNS, assemble, assert_published, candidate_static, earlier_cases, read, save

OUTPUT = REPO/"docs/final-evaluation/history-static-ablation"
HISTORY = (1,3,5,None)
# Use the same exact fixed recipe as the preceding CPU controls.
DEPTH, CUT = 6, (100,50)
STATIC_GROUPS = {
    "ast": tuple(i for i,n in enumerate(STATIC_COLUMNS) if n.startswith(("Ast","TypeAst"))),
    "mutation": tuple(i for i,n in enumerate(STATIC_COLUMNS) if n in ("Complexity","NumTieDeps") or n.startswith("TypeMutant_")),
    "change": tuple(i for i,n in enumerate(STATIC_COLUMNS) if n in
                    ("NumHunks","MutantOnModification","NumConditional","ChangesCondition")),
}
ALL_COLS = tuple(range(len(STATIC_COLUMNS)))
assert sorted(i for group in STATIC_GROUPS.values() for i in group) == list(ALL_COLS)
VARIANTS = {
    "full": ALL_COLS,
    **{f"no_{name}":tuple(i for i in ALL_COLS if i not in cols) for name,cols in STATIC_GROUPS.items()},
    **{f"only_{name}":cols for name,cols in STATIC_GROUPS.items()},
    "no_static": (),
    "no_change_neutral": tuple(i for i in ALL_COLS if i not in STATIC_GROUPS["change"]),
    "no_static_neutral": (),
}


def load_fresh(keys):
    paths = read(FRESH/"cohort.json")["cases"]
    usable = [c for c in paths if (Path(c["path"])/"labels.json").is_file() and
              all((FRESH/model/"features"/(c["post"]+".json")).is_file() for model in keys)]
    return paths,usable


def fresh_matrices(cases, model):
    data, bases, semantics = {}, {}, {}
    costs = dict(input_tokens=0,output_tokens=0,requests=0)
    for case in cases:
        uid = case["post"]
        folder = Path(case["path"])
        plan = read(folder/"plan.json")
        candidates = plan["candidates"]
        ids = [r["id"] for r in candidates]
        target = read(folder/"labels.json")
        if set(target)!=set(ids) or len(ids)!=len(target):
            raise ValueError("Fresh labels and candidate populations differ")
        bases[uid] = candidate_static(case,plan)
        decisions = read(FRESH/model/"features"/(uid+".json"))
        response = decisions["mutants"]
        if len(response)!=len(ids) or set(response)!=set(ids):
            raise ValueError("Fresh model coverage differs")
        for receipt in decisions["usage"]:
            for field in ("input_tokens","output_tokens"):
                costs[field] += receipt[field]
            costs["requests"] += receipt.get("requests",1)
        intent = decisions["commit"]
        inp = [np.tile(vector(intent,{name:choices}),(len(ids),1)) for name,choices in COMMIT_FEATURES.items()]
        inp.extend(np.asarray([vector(response[mutant_id],{name:choices}) for mutant_id in ids])
                     for name,choices in MUTANT_FEATURES.items())
        semantics[uid] = inp
        data[uid] = dict(ids=np.asarray(ids),y=np.asarray([(-1 if target[mid]["relevant"] is None
                         else int(target[mid]["relevant"])) for mid in ids]),
                         distance=np.asarray([r["distance"] for r in candidates]),case=case)
    return data,bases,semantics,costs


def make_matrix(static, semantics, columns, include_semantic):
    return {uid:np.column_stack((features[:,list(columns)],*semantics[uid])) if include_semantic
            else features[:,list(columns)] for uid,features in static.items()}


def score_case(c, data, matrix, earlier, count, use_geometric_tie):
    uid = c["post"]
    prior = earlier[uid] if count is None else earlier[uid][-count:]
    if prior:
        scores,trees,reason = fit_predict(data,matrix,prior,[uid],DEPTH,(CUT,))[CUT]
    else:
        scores,trees,reason = -data[uid]["distance"].astype(float),0,"distance_no_history"
    info = data[uid]
    if use_geometric_tie or trees == 0:
        rank = np.lexsort((info["ids"],info["distance"],-scores))
    else:
        rank = np.lexsort((info["ids"],-scores))
    return dict(post=uid, project=c["project"], case=c["case"], history=len(prior), earlier=prior,
                positive_ranks=(np.flatnonzero(info["y"][rank]==1)+1).tolist(),
                candidates=len(rank),trees=trees,fit=reason)


def baseline(targets,data):
    empty = {c["post"]:[] for c in targets}
    return [score_case(c,data,{},empty,None,True) for c in targets]


def run_arm(arm, targets, data, static, semantics, prior):
    source, variant, history = arm
    columns = VARIANTS[variant]
    matrix = make_matrix(static,semantics,columns,source!="static")
    geometric_tie = not variant.endswith("_neutral")
    return [score_case(c,data,matrix,prior,history,geometric_tie) for c in targets]


def rank_summary(rows):
    positive = [r["positive_ranks"] for r in rows if r["positive_ranks"]]
    ranks = [rank for group in positive for rank in group]
    total = len(ranks)
    hits = {str(k):sum(rank<=k for rank in ranks) for k in (20,50)}
    curve = [sum(rank<=k for rank in ranks)/total for k in range(51)] if total else [None]*51
    macro = {str(k):float(np.mean([sum(rank<=k for rank in group)/len(group) for group in positive]))
             if positive else None for k in (20,50)}
    return dict(commits=len(rows),candidates=sum(row["candidates"] for row in rows),positives=total,
                positive_commits=len(positive),hits=hits,recall=curve,macro=macro,
                trained=sum(row["trees"]>0 for row in rows),
                prior_median=float(np.median([row["history"] for row in rows])) if rows else None)


def arm_name(source, variant, width):
    return f"{source}/{variant}/{width if width is not None else 'all'}"


def audit(targets,data,prior):
    for c in targets:
        uid = c["post"]
        if not all(data[k]["case"]["project"] == c["project"]
                   and int(data[k]["case"]["date"]) < int(c["date"]) for k in prior[uid]):
            raise ValueError(f"Future or cross-project training for {uid}")


def study(include_fresh):
    published = read(REPO/"docs/final-evaluation/all-methods.json")
    latest = {r["post"] for r in published["methods"]["distance"]["latest"]["rows"]}
    q, sol = assemble("qwen8"), assemble("sol")
    old_cases,old_data,_,static,qwen_sem = q
    # Validate reused features and the original learning pipeline before any ablation.
    assert_published(*q,model="qwen8")
    assert_published(*sol,model="sol")
    sol_sem = sol[-1]
    dominant = [uid for uid,row in old_data.items() if (row["y"]==1).sum()==39]
    if len(dominant)!=1:
        raise ValueError("Expected the known 39-positive Coreutils target")
    dominant = dominant[0]
    prior = earlier_cases(old_cases)
    audit(old_cases,old_data,prior)
    widths = [(m,"full",n) for m in ("static","qwen8","sol") for n in HISTORY]
    groups = [(m,g,None) for m in ("static","qwen8","sol") for g in VARIANTS
              if g!="full" and (not g.startswith("no_static") or m!="static")]
    arms = widths+groups
    semantics = {"static":{}, "qwen8":qwen_sem,"sol":sol_sem}
    runs = {"distance":baseline(old_cases,old_data)}
    no_dominant = [c for c in old_cases if c["post"]!=dominant]
    masked_prior = {uid:[p for p in values if p!=dominant] for uid,values in prior.items()}
    refit = {"distance":baseline(no_dominant,old_data)}

    def one(arm):
        source,variant,width = arm
        key = arm_name(source,variant,width)
        return (key,run_arm(arm,old_cases,old_data,static,semantics[source],prior),
                run_arm(arm,no_dominant,old_data,static,semantics[source],masked_prior))
    with ThreadPoolExecutor(max_workers=12) as pool:
        for key,orig,masked in pool.map(one,arms):
            runs[key] = orig
            refit[key] = masked
    results = {key:dict(all=rank_summary(rows),latest=rank_summary([r for r in rows if r["post"] in latest]),
                        exclude_target=rank_summary([r for r in rows if r["post"]!=dominant]),
                        exclude_target_and_training=rank_summary(refit[key]),
                        by_project={p:rank_summary([r for r in rows if r["project"]==p])
                                    for p in sorted({r["project"] for r in rows})})
               for key,rows in runs.items()}
    fresh = None
    if include_fresh:
        candidates, targets = load_fresh(("qwen8","sol"))
        if not targets:
            raise RuntimeError("No unseen cases have agreed labels and both model responses")
        if set(c["post"] for c in targets)&set(old_data):
            raise ValueError("Unseen cohort overlaps the original targets")
        q_data,q_bases,q_sem,q_cost = fresh_matrices(targets,"qwen8")
        _,_,s_sem,s_cost = fresh_matrices(targets,"sol")
        data, matrix = old_data|q_data,static|q_bases
        total_cases = sorted([*old_cases,*targets],key=lambda c:(int(c["date"]),c["post"]))
        step_prior = earlier_cases(total_cases)
        audit(targets,data,step_prior)
        frozen_prior = {uid:[p for p in history if p in old_data] for uid,history in step_prior.items()}
        audit(targets,data,frozen_prior)
        src = {"static":{},"qwen8":qwen_sem|q_sem,"sol":sol_sem|s_sem}
        base = baseline(targets,data)

        def fresh_one(arm):
            label = arm_name(*arm)
            return (label,run_arm(arm,targets,data,matrix,src[arm[0]],step_prior),
                    run_arm(arm,targets,data,matrix,src[arm[0]],frozen_prior))
        fresh_scores = {"distance":dict(prequential=rank_summary(base),frozen_legacy=rank_summary(base))}
        fresh_ranks = {"distance":base}
        with ThreadPoolExecutor(max_workers=12) as pool:
            for name,steps,frozen in pool.map(fresh_one,arms):
                fresh_scores[name] = dict(prequential=rank_summary(steps),frozen_legacy=rank_summary(frozen))
                fresh_ranks[name] = steps
        fresh = dict(requested=len(candidates),requested_candidates=sum(c["size"] for c in candidates),
                     matched=len(targets),matched_cases=[c["case"] for c in targets],
                     unmatched=[c["case"] for c in candidates if c not in targets],metrics=fresh_scores,
                     ranks=fresh_ranks,usage={"qwen8":q_cost,"sol":s_cost},
                     extraction_timing={model:read(FRESH/model/"timing.json") for model in ("qwen8","sol")
                                        if (FRESH/model/"timing.json").is_file()},
                     oracle=read(FRESH/"oracle-timing.json"))
    save(OUTPUT/"results.json",dict(metrics=results,ranks=runs,refit_ranks=refit,dominant=dominant,
                                   static_groups={k:[STATIC_COLUMNS[i] for i in cols] for k,cols in STATIC_GROUPS.items()},
                                   known_new_model_calls=0,settings=dict(depth=DEPTH,trees=CUT[0],patience=CUT[1],
                                   min_child_weight=1),fresh=fresh))
    print(OUTPUT/"results.json",len(results),"conditions",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh",action="store_true")
    study(parser.parse_args().fresh)
