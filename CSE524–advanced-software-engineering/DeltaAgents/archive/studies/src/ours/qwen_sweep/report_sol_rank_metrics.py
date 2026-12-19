"""Offline prediction and test-selection metrics for saved Sol rankings."""
import argparse
from pathlib import Path
import statistics
import tarfile
import json

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from cohort_data import ARCHIVE, read, save
from evaluate import stage_groups
from ours.evaluation.mudelta import evaluate_commit
from run_sol_direct_rank import CHECK, SWEEP, summarize as direct
from run_sol_paired_rank import PREFIX, score as paired
from run_sol_sweep import RUN, cohorts
from score_sol_sweep import FIXED, fit_path, load

K = (5, 10, 20, 50, 100)


def order(info, scores):
    rank = np.lexsort((info["ids"], info["distance"], -scores))
    return info["ids"][rank].tolist()


def baseline(cases, data, matrix, stage="development"):
    selected = {c["post"] for c in cases}
    methods = {"distance": {}, "static": {}, "sol_xgb": {}}
    for earlier, targets in stage_groups(cohorts(), stage):
        if not selected.intersection(targets):
            continue
        scores = {}
        for name, arm in (("static", ("static", "")), ("sol_xgb", ("full", "24"))):
            scores[name] = fit_path(data, matrix[arm], earlier, targets, FIXED[:3], (FIXED[3:],))[FIXED[3:]][0]
        offset = 0
        for u in targets:
            info = data[u]
            end = offset + len(info["ids"])
            if u in selected:
                methods["distance"][u] = order(info, -info["distance"])
                for name, pred in scores.items():
                    methods[name][u] = order(info, pred[offset:end])
            offset = end
    return methods


def measurements(archive, case):
    folder = case["project"] + "/" + case["post"][:12]
    first, repeat = [json.load(archive.extractfile(f"{folder}/{name}"))
                     for name in ("post.json", "repeat/post.json")]
    tests = [t for t,o in first["original"].items() if o is not None and o == repeat["original"][t]]
    return {key: [t for t in tests if (derived := m["outcomes"].get(t)) is not None
                  and derived != first["original"][t]
                  and derived == repeat["mutants"][key]["outcomes"].get(t)]
            for key,m in first["mutants"].items()}


def per_case(ranked, info, kills):
    y = {key: int(label) for key,label in zip(info["ids"],info["y"],strict=True)}
    if len(ranked) != len(y) or set(ranked) != y.keys():
        raise ValueError("Ranking is not a complete permutation")
    labels = np.array([y[x] for x in ranked])
    pos = np.flatnonzero(labels==1)+1
    row = dict(case=info["case"]["case"], positive_ranks=pos.tolist(), candidates=len(ranked),
               budgets={str(k): dict(hits=int((labels[:k]==1).sum()), reviewed=min(k,len(labels)),
                                     unknown=int((labels[:k]<0).sum())) for k in K})
    known = labels >= 0
    if len(set(labels[known])) == 2:
        score = -np.arange(len(labels))[known]
        p, r, _ = precision_recall_curve(labels[known], score)
        row.update(roc_auc=roc_auc_score(labels[known],score), pr_auc=auc(r,p),
                   average_precision=average_precision_score(labels[known],score))
    for mode in ("relevant", "all_killable"):
        data = [dict(id=key, kills=kills[key], relevant=(y[key]==1 if mode=="relevant" else True),
                     in_changed_component=True) for key in ranked]
        if not any(x["relevant"] and x["kills"] for x in data):
            continue
        budget = min(100, len(data)) if mode=="relevant" else len(data)
        runs = evaluate_commit(data, -np.arange(len(data)), (), 100, budget, 2021)
        curves = [rms for rms,_ in runs["mudelta"]]
        mean_curve = [statistics.fmean(v) for v in zip(*curves)]
        if mode == "relevant":
            row["rms_star"] = {str(k): mean_curve[min(k,budget)-1] for k in K}
            areas = np.array([statistics.fmean(c) for c in curves])
            random_areas = np.array([statistics.fmean(c) for c,_ in runs["random"]])
            row["rms_star_median_area"] = statistics.median(areas)
            comparisons = areas[:,None] - random_areas
            row["rms_star_a12_vs_random"] = float(np.mean(comparisons > 0) + .5*np.mean(comparisons == 0))
        else:
            row["work_to_75pct_dominator"] = statistics.median(
                next(i for i,x in enumerate(c,1) if x>=.75) for c in curves)
    return row


def aggregate(rows):
    pos = [r for row in rows for r in row["positive_ranks"]]
    at = {}
    for k in map(str,K):
        hits, selected, unknown = (sum(r["budgets"][k][f] for r in rows) for f in ("hits","reviewed","unknown"))
        precision, recall = hits / selected, (hits / len(pos) if pos else 0)
        at[k] = dict(hits=hits, reviewed=selected, unknown=unknown, precision=precision,
                     recall_confirmed=recall, f1_at_k=2*hits/(len(pos)+selected))
    return dict(cases=rows, budgets=at, positives=len(pos),
                mean_reciprocal_positive_rank=statistics.fmean(1/r for r in pos) if pos else None,
                macro={field: dict(value=statistics.fmean(values), cases=len(values))
                       for field in ("average_precision","roc_auc","pr_auc","rms_star_median_area",
                                     "rms_star_a12_vs_random","work_to_75pct_dominator")
                       if (values := [r[field] for r in rows if field in r])})


def final_report(path, output):
    report = read(path)
    if not report["cases"]:
        return
    frozen = cohorts()
    complete = set(report["cases"])
    cases = [c for c in frozen if c["post"] in complete]
    data, matrix, _ = load(frozen, ["24"])
    methods = baseline(cases, data, matrix, "holdout")
    methods["paired"] = {r["post"]:r["ranked_ids"] for r in
                         paired(report["variant"],report["merge"],cases,data)["rows"]}
    with tarfile.open(ARCHIVE/"observations.tar.gz") as archive:
        kills = {c["post"]:measurements(archive,c) for c in cases}
    results = {name:aggregate([per_case(ranks[u], data[u], kills[u]) for u in kills])
               for name,ranks in methods.items()}
    save(output,dict(results=results, cases=len(cases), status=report["status"],
                     stable_kills="Repeated post-commit outcomes differing from original",
                     fault_apfd="Unavailable without independently identified fault-revealing tests"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-result", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expansion", type=Path)
    parser.add_argument("--final-check", type=Path)
    args = parser.parse_args()
    if args.final_check:
        final_report(args.final_check,args.output)
        return
    if args.paired_result is None:
        parser.error("--paired-result is required without --final-check")
    ids = set(SWEEP + CHECK)
    dev = [c for c in cohorts() if c["split"] != "holdout"]
    extra = set(read(args.expansion)["cases"]) if args.expansion else set()
    cases = {c["post"]: c for c in dev if c["post"][:8] in ids or c["post"] in extra}
    data, matrix, _ = load(dev, ["24"])
    stages = {phase:[c for c in cases.values() if c["post"][:8] in tags]
              for phase,tags in (("sweep", SWEEP), ("check", CHECK))}
    if extra:
        stages["extension"] = [c for c in cases.values() if c["post"] in extra]
    methods = baseline(list(cases.values()),data,matrix)
    old = read(RUN / "direct-ranking-v1/summary.json")
    methods["old_direct_rank"] = {r["post"]:r["ranked_ids"]
                                  for phase in ("sweep", "check")
                                  for r in direct(old["winner"],stages[phase],data)["rows"]}
    for name,path in (("paired",RUN/PREFIX/"summary.json"), ("change_context",args.paired_result)):
        winner = read(path)["winner"]
        methods[name] = {r["post"]:r["ranked_ids"] for group in stages.values()
                         for r in paired(winner["variant"],winner["merge"],group,data)["rows"]}
    with tarfile.open(ARCHIVE/"observations.tar.gz") as archive:
        kills = {u:measurements(archive,c) for u,c in cases.items()}
    results = {}
    for method,m in methods.items():
        rows = {u:per_case(rank,data[u],kills[u]) for u,rank in m.items()}
        original = stages["sweep"] + stages["check"]
        groups = dict(stages, all=original)
        if extra:
            groups["expanded_total"] = list(cases.values())
        results[method] = {name:aggregate([rows[c["post"]] for c in group])
                           for name,group in groups.items() if all(c["post"] in rows for c in group)}
    save(args.output,dict(results=results,stable_kills="Matching repeated post-commit observation different from original",
                          fault_apfd="Unavailable without independently identified fault-revealing tests",
                          rms_star="100 seeded runs replaying stable recorded kills; curve through min(100, candidates)",
                          roc_pr="Macro over commits with confirmed positives and negatives; unknowns excluded",
                          experimental_status="Reused known development commits; no independent validation"))


if __name__ == "__main__":
    main()
