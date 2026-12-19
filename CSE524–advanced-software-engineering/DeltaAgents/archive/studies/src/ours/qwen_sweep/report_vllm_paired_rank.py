"""Compare saved vLLM rankings with Sol and deterministic baselines."""
import tarfile

from cohort_data import ARCHIVE, save
from report_sol_rank_metrics import aggregate, baseline, measurements, per_case
from run_sol_paired_rank import score
from run_sol_sweep import RUN, cohorts
from run_vllm_paired_rank import MODELS, OUT, read
from score_sol_sweep import load

MERGE = "tier_percentile_distance"


def ranked(report):
    return {r["post"]:r["ranked_ids"] for r in report["rows"]}


def main():
    all_cases = cohorts()
    held = [c for c in all_cases if c["split"] == "holdout"]
    dev = [c for c in all_cases if c["split"] == "development"]
    data, matrix, _ = load(all_cases,["24"])
    methods = baseline(held,data,matrix,"holdout")
    methods["sol_pair24"] = ranked(score("pair24",MERGE,held,data))
    sol_width = RUN/"width-selection/summary.json"
    if sol_width.exists():
        sol = read(sol_width).get("final")
        if sol and {r["post"] for r in sol["rows"]} == set(methods["sol_pair24"]):
            methods["sol_selected_width"] = ranked(sol)
    runtimes = {}
    tuning = {}
    for model in MODELS:
        p = OUT/model/"summary.json"
        if not p.exists():
            continue
        report = read(p)
        methods[model+"_selected"] = ranked(report["final"])
        methods[model+"_pair24"] = ranked(report["matched_pair24"])
        runtimes[model] = dict(info=report["runtime"], format=report["format"])
        tuning[model] = dict(winner=report["winner"],
                             paired24_fixed=next(v["hits_at"] for v in report["development"]
                                                 if (v["variant"],v["merge"])==("pair24",MERGE)),
                             results=[dict(variant=v["variant"],merge=v["merge"],hits_at=v["hits_at"],
                                           reciprocal_rank=v["reciprocal_rank"],usage=v["usage"])
                                      for v in report["development"]])
    with tarfile.open(ARCHIVE/"observations.tar.gz") as archive:
        kills = {c["post"]:measurements(archive,c) for c in held}
    results = {name:aggregate([per_case(rank[u],data[u],k) for u,k in kills.items()])
               for name,rank in methods.items()}
    grades = OUT/"grade/summary.json"
    graded = read(grades) if grades.exists() else {}
    for model, report in graded.items():
        results[model+"_independent_grade"] = report["holdout"]
    save(OUT/"comparison.json",dict(results=results,runtimes=runtimes,tuning=tuning,
         completed_models=list(runtimes), planned_models=list(MODELS),
         grading={model:{k:v for k,v in run.items() if k!="holdout"} for model,run in graded.items()},
         sol_development_pair24=score("pair24",MERGE,dev,data)["metrics"],
         notes="Complete matched final population. Source packets reuse cached Sol commit summaries. "
               "ROC/PR are macro-averaged over commits with known positives and negatives. "
               "Test metrics use repeated post-commit outcomes and are simulations."))
    for m,row in results.items():
        print(m, "Top-10",row["budgets"]["10"]["hits"],"Top-50",row["budgets"]["50"]["hits"],
              "PR-AUC", round(row["macro"]["pr_auc"]["value"],3),flush=True)


if __name__=="__main__":
    main()
