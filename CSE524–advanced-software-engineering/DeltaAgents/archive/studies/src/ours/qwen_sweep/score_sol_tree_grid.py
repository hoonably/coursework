"""Search cached XGBoost feature models with chronological development folds."""
import itertools
import time

from cohort_data import save
from evaluate import metrics, stage_groups
from run_sol_sweep import RUN, cohorts
from score_sol_sweep import CUTS, FIXED, evaluate, fixed_specs, hits_key, load, other_metrics

ARMS = (("static", ""), ("commit", ""), ("mutant", "24"), ("full", "24"))
PARAMETERS = tuple(itertools.product((1, 3, 6, 12), (.03, .1, .3), ("one", "sqrt", "ratio")))


def preference(rows, params):
    secondary = other_metrics(rows)
    return (*hits_key(rows), -secondary["5"]["hits"], -secondary["20"]["hits"], params)


def summarize(result):
    return dict(arm=result[0], parameters=result[1])


def row_stats(rows):
    return dict(metrics=metrics(rows), at_other_budgets=other_metrics(rows),
                cases=[{k:r[k] for k in ("case","hits","rounds","rule")} for r in rows])


def main():
    start = time.monotonic()
    cases = cohorts()
    data, features, _ = load(cases, ["24"])
    development = list(stage_groups(cases,"development"))
    final = list(stage_groups(cases,"holdout"))
    specs = [(a,p,CUTS) for a in ARMS for p in PARAMETERS]
    print(f"Training {len(specs)*len(development)} shared paths for {len(specs)*len(CUTS)} configurations",flush=True)
    dev = evaluate(data,features,development,specs)
    selected = [min((k for k in dev if k[0]==a),key=lambda k:preference(dev[k],k[1])) for a in ARMS]
    report = dict(validation="Chronological development selection; retrospective reuse of existing final cohort",
                  search=dict(depths=(1,3,6,12),learning_rates=(.03,.1,.3),positive_weights=("one","sqrt","ratio"),
                              caps_and_patience=CUTS,configurations=len(dev)),
                  development=[dict(**summarize(k),**row_stats(dev[k])) for k in sorted(dev)])
    save(RUN/"broader-tree-grid-lock.json",dict(selected=[summarize(k) for k in selected]))
    print("Locked",selected,flush=True)
    locked = [(a,p[:3],(p[3:],)) for a,p in selected]
    hold = evaluate(data,features,final,list(dict.fromkeys(locked+fixed_specs(ARMS))))
    report["final"] = [dict(**summarize(k),selected_on_development=k in selected,**row_stats(rows))
                       for k,rows in hold.items()]
    report["seconds"] = round(time.monotonic()-start,2)
    save(RUN/"broader-tree-grid.json",report)
    print("Saved XGBoost grid",len(dev),"configurations",report["seconds"],flush=True)


if __name__=="__main__":
    main()
