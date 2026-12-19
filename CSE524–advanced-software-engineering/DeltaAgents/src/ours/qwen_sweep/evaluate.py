"""Choose settings chronologically, then score locked methods on the untouched final commits."""
import argparse
import csv
import gzip
import itertools
import json
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import xgboost as xgb

from cohort_data import ARCHIVE, BATCH, DEPTHS, EXTRA, PATIENCES, PROJECTS, RADII, REPORT, TREES, digest, read, save
from extract import tasks, unpack
from selection import history_vectors
from feature_baseline import features as static_features
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES

ARMS = [("static", 0, 0), ("commit", 0, 0)] + [("full", r, e) for r in RADII for e in EXTRA]
GRID = list(itertools.product(DEPTHS, TREES, PATIENCES))
SEED = 2021


def vector(result, fields):
    return [int(result[name] == option) for name, choices in fields.items() for option in choices]


def add_cost(total, part):
    for key in ("requests", "input_tokens", "output_tokens", "seconds"):
        total[key] = total.get(key, 0) + part[key]


def assemble(work, cases):
    by_case = {}
    matrix = {arm: {} for arm in ARMS}
    costs = {arm: {} for arm in ARMS}
    for c in cases:
        uid = c["post"]
        folder = Path(c["path"])
        plan = read(folder/"plan.json")
        rows = plan["candidates"]
        truth = read(folder/"evaluation.json")
        ids = [r["id"] for r in rows]
        y = np.array([(-1 if truth[k] is None else int(truth[k])) for k in ids], dtype=int)
        intent = read(work/"intents"/(uid+".json"))
        array = np.array([static_features(r) for r in rows],dtype=np.float32)
        commit = np.hstack((array, np.tile(vector(intent["result"], COMMIT_FEATURES),(len(rows),1))))
        by_case[uid] = dict(case=c, ids=np.array(ids), y=y, distance=np.array([r["distance"] for r in rows]))
        matrix[ARMS[0]][uid] = array
        matrix[ARMS[1]][uid] = commit
        costs[ARMS[0]][uid] = {"requests":0,"seconds":0,"input_tokens":0,"output_tokens":0}
        costs[ARMS[1]][uid] = intent["cost"].copy()
        for arm in ARMS[2:]:
            costs[arm][uid] = intent["cost"].copy()
            matrix[arm][uid] = np.full((len(rows),sum(map(len,MUTANT_FEATURES.values()))),np.nan,dtype=np.float32)
    for name, case, lo, radius, adaptive in tasks(cases):
        uid = case["post"]
        data = unpack(work/"batches"/(name+".json.gz"))
        ids = by_case[uid]["ids"][lo:lo+BATCH].tolist()
        if data["ids"] != ids or len(data["initial"]) != len(ids) or data["name"] != name:
            raise ValueError("Unaligned inference results")
        for extra in (EXTRA[1:] if adaptive else (0,)):
            arm = ("full",radius,extra)
            part = data["settings"][str(extra)]
            if len(part["decisions"]) != len(ids):
                raise ValueError("Incomplete decisions")
            matrix[arm][uid][lo:lo+len(ids)] = [vector(d,MUTANT_FEATURES) for d in part["decisions"]]
            add_cost(costs[arm][uid], data["cost"])
            add_cost(costs[arm][uid], part["cost"])
    for arm in ARMS[2:]:
        for uid, vals in matrix[arm].items():
            if not np.isfinite(vals).all() or not (vals.sum(axis=1)==len(MUTANT_FEATURES)).all():
                raise ValueError("Incomplete semantic feature matrix")
            matrix[arm][uid] = np.hstack((matrix[ARMS[1]][uid],vals))
    return by_case, matrix, costs


def stage_groups(cases, stage):
    for project in PROJECTS:
        group = [c for c in cases if c["project"]==project]
        if stage == "development":
            for idx, c in enumerate(group):
                if c["split"] == stage:
                    yield [v["post"] for v in group[:idx]], [c["post"]]
        else:
            yield [v["post"] for v in group if v["split"]!="holdout"], [v["post"] for v in group if v["split"]=="holdout"]


def early_rounds(history, n, patience):
    top, best, stale = -np.inf, 0, 0
    for i, val in enumerate(history[:n]):
        if val > top:
            top, best, stale = val, i+1, 0
        else:
            stale += 1
        if stale >= patience:
            break
    return best


def fit_predict(data, xs, older, targets, depth, configs, *, min_child_weight=1, device="cpu"):
    def join(commits):
        yy = np.concatenate([data[u]["y"] for u in commits])
        xx = np.concatenate([xs[u] for u in commits])
        return xx[yy>=0], yy[yy>=0]
    x, y = join(older)
    combined = np.concatenate([xs[u] for u in targets])
    if len(set(y)) < 2:
        # Predeclared cold-start ranking. No labels from later commits are borrowed.
        return {cfg:(np.concatenate([-data[u]["distance"].astype(float) for u in targets]),0,"distance")
                for cfg in configs}
    # Use the latest contiguous historical commit suffix with both classes on both sides.
    valid = None
    for i in range(len(older)-1, 0, -1):
        xt, yt = join(older[:i])
        xv, yv = join(older[i:])
        if len(set(yt)) == 2 and len(set(yv)) == 2:
            x, y, valid = xt, yt, (xv,yv)
            break
    cap = max(n for n,p in configs)
    model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="aucpr", max_depth=depth,
                              n_estimators=cap, tree_method="hist", n_jobs=1, random_state=SEED,
                              min_child_weight=min_child_weight, device=device,
                              early_stopping_rounds=(max(p for n,p in configs) if valid is not None else None))
    model.fit(x,y,eval_set=[valid] if valid is not None else None, verbose=False)
    curve = model.evals_result()["validation_0"]["aucpr"] if valid is not None else None
    predictions, result = {}, {}
    for n,pat in configs:
        best = early_rounds(curve,n,pat) if curve is not None else n
        if best not in predictions:
            predictions[best] = model.predict_proba(combined, iteration_range=(0,best))[:,1]
        result[n,pat] = (predictions[best],best,"early_stop" if curve is not None else "fixed_trees")
    return result


def score(data, scores):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ranking")
    k = min(10,len(scores))
    order = np.lexsort((data["ids"], data["distance"], -scores))[:k]
    y = data["y"]
    return dict(post=data["case"]["post"], project=data["case"]["project"], case=data["case"]["case"],
                selected=k, hits=int((y[order]==1).sum()), unknown_selected=int((y[order]<0).sum()),
                positives=int((y==1).sum()), candidates=len(y), unknown=int((y<0).sum()),
                selected_ids=data["ids"][order].tolist())


def run_fold(job):
    arm, depth, model_configs, prior, targets, data, matrix = job
    pred = fit_predict(data,matrix[arm],prior,targets,depth,model_configs)
    records = {}
    for (n,p), (sc,rounds,rule) in pred.items():
        offset = 0
        outcomes = []
        for uid in targets:
            count = len(data[uid]["y"])
            outcomes.append({**score(data[uid],sc[offset:offset+count]), "rounds":rounds, "fit":rule})
            offset += count
        records[(*arm,depth,n,p)] = outcomes
    return records


def calculate(cases, data, matrix, configs, stage):
    grouped = {}
    for method, r,e,d,n,p in configs:
        grouped.setdefault(((method,r,e),d), []).append((n,p))
    jobs = [(arm,d,limits,older,targets,data,matrix) for older,targets in stage_groups(cases,stage)
            for (arm,d),limits in grouped.items()]
    rows = {key:[] for key in configs}
    with ThreadPoolExecutor(max_workers=min(12,len(jobs))) as pool:
        for out in pool.map(run_fold,jobs):
            for key,records in out.items():
                rows[key].extend(records)
    return rows


def metrics(rows):
    total = {k:sum(r[k] for r in rows) for k in ("hits","selected","positives","unknown_selected","unknown","candidates")}
    return {**total,"precision_lower":total["hits"]/total["selected"],
            "recall_confirmed":total["hits"]/total["positives"] if total["positives"] else None}


def choice_order(config, outcomes, costs):
    mode,r,e,d,n,p = config
    data = outcomes[config]
    cost = sum(costs[config[:3]][row["post"]]["requests"] for row in data)
    return (-sum(row["hits"] for row in data),cost,ARMS.index(config[:3]),d,n,p)


def write_table(path,rows):
    with NamedTemporaryFile(mode="w",dir=path.parent,delete=False,newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    Path(f.name).replace(path)


def config_dict(key):
    return dict(zip(("features","initial_radius","extra_radius","depth","max_trees","patience"),key,strict=True))


def evaluate(work):
    start = time.monotonic()
    protocol = read(work/"protocol.json")
    cases = protocol["cases"]
    data,matrix,costs = assemble(work,cases)
    configs = [(*arm,*cfg) for arm in ARMS for cfg in GRID]
    dev = calculate(cases,data,matrix,configs,"development")
    ranked = sorted(configs,key=lambda key:choice_order(key,dev,costs))
    best = ranked[0]
    winners = {m:next(key for key in ranked if key[0]==m) for m in ("static","commit","full")}
    winners["pilot_defaults"] = ("full",12,55,10,3000,50)
    REPORT.mkdir(parents=True,exist_ok=True)
    decision = dict(winner=config_dict(best), locked_arms={m:config_dict(k) for m,k in winners.items()},
                    selection="confirmed hits across 9 development commits; ties use cost and simplicity")
    save(work/"locked.json",decision)
    # Locked models, the original preset and fixed naive references share the same holdout.
    held = calculate(cases,data,matrix,list(dict.fromkeys(winners.values())),"holdout")
    table, heldrows = [], []
    for key in ranked:
        row = {**config_dict(key),**metrics(dev[key])}
        for project in PROJECTS:
            row[project+"_hits"] = sum(x["hits"] for x in dev[key] if x["project"]==project)
        row["requests"] = sum(costs[key[:3]][r["post"]]["requests"] for r in dev[key])
        table.append(row)
    write_table(REPORT/"development.csv",table)
    def detail(stage, method, rows):
        for r in rows:
            heldrows.append(dict(split=stage,method=method,case=r["case"],project=r["project"],post=r["post"],
                            selected=r["selected"],hits=r["hits"],confirmed_positive=r["positives"],
                            unknown_selected=r["unknown_selected"], fit=r.get("fit","fixed"), trees=r.get("rounds",0),
                            selected_ids=" ".join(r["selected_ids"])))
    parent_scores = {}
    with tarfile.open(ARCHIVE / "observations.tar.gz") as tar:
        for c in cases:
            if c["split"] == "history":
                continue
            uid = c["post"]
            prefix = c["project"] + "/" + uid[:12] + "/"
            history = history_vectors(json.load(tar.extractfile(prefix + "pre.json")))
            vec = np.array([len(history[k]["killed"]) for k in data[uid]["ids"]],dtype=float)
            parent_scores[uid] = vec
            published = json.load(tar.extractfile(prefix + "static.json"))["selections"]["parent_kill_count"]
            computed = score(data[uid], vec)["selected_ids"]
            if computed[:len(published)] != published:
                raise ValueError("Parent baseline differs at original budget")
    summary = {}
    for stage, runs in (("development",dev),("holdout",held)):
        summary[stage] = {}
        targets = [c for c in cases if c["split"]==stage]
        for method, key in winners.items():
            rows = runs[key]
            detail(stage,method,rows)
            summary[stage][method] = {"all":metrics(rows),**{p:metrics([r for r in rows if r["project"]==p]) for p in PROJECTS}}
        distance = [score(data[c["post"]],-data[c["post"]]["distance"].astype(float)) for c in targets]
        detail(stage,"distance",distance)
        summary[stage]["distance"] = {"all":metrics(distance),**{p:metrics([r for r in distance if r["project"]==p]) for p in PROJECTS}}
        parent = [score(data[c["post"]],parent_scores[c["post"]]) for c in targets]
        detail(stage,"parent_kill_count",parent)
        summary[stage]["parent_kill_count"] = {"all":metrics(parent),**{p:metrics([r for r in parent if r["project"]==p]) for p in PROJECTS}}
        summary[stage]["random_expected_hits"] = {p:sum(r["selected"]*r["positives"]/r["candidates"] for r in distance if r["project"]==p) for p in PROJECTS}
    write_table(REPORT/"cases.csv",heldrows)
    usage=[]
    for arm in ARMS:
        total={}
        for v in costs[arm].values():
            add_cost(total,v)
        usage.append(dict(features=arm[0],initial_radius=arm[1],extra_radius=arm[2],**total))
    write_table(REPORT/"costs.csv",usage)
    # Compact feature matrices allow the sweep and holdout to be audited without another inference run.
    payload = {c["post"]:dict(project=c["project"],case=c["case"],split=c["split"],ids=data[c["post"]]["ids"].tolist(),
            confirmed_labels=data[c["post"]]["y"].tolist(), static=matrix[ARMS[0]][c["post"]].astype(int).tolist(),
            commit=matrix[ARMS[1]][c["post"]][0,matrix[ARMS[0]][c["post"]].shape[1]:].astype(int).tolist(),
            mutant_features={f"{r}-{e}":matrix["full",r,e][c["post"]][:,matrix[ARMS[1]][c["post"]].shape[1]:].astype(int).tolist()
                             for r in RADII for e in EXTRA}) for c in cases}
    (REPORT/"features.json.gz").write_bytes(gzip.compress(json.dumps(payload,separators=(",",":")).encode(),mtime=0))
    save(REPORT/"summary.json",dict(**decision, results=summary, configurations=len(ranked),
         development_tied_best=sum(e["hits"]==table[0]["hits"] for e in table), inputs=protocol["identity"],
         splits=[{k:v for k,v in c.items() if k!="path"} for c in cases],xgboost=xgb.__version__,
         feature_matrix_sha256=digest(REPORT/"features.json.gz"), analysis_seconds=time.monotonic()-start,
         hardware=[read(p) for p in sorted(work.glob("gpu-*.json"))],eval_sha256=digest(Path(__file__))))
    print(json.dumps(dict(**decision, development=summary["development"][best[0]]["all"],
                          holdout=summary["holdout"][best[0]]["all"]),indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    evaluate(parser.parse_args().work)
