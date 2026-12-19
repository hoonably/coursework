"""Compare full-cohort Sol features with chronological Top-10 ranking."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import itertools
import json
import math

import numpy as np
import xgboost as xgb

from codex_blind import audit, normalize
from cohort_data import PROJECTS, REPORT, digest, read, save
from evaluate import early_rounds, fit_predict, metrics, score, stage_groups, vector
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
from run_sol_sweep import RUN, cohorts, context_policy

FIXED = (6, .3, "one", 100, 50)
MODES = ("static", "commit", "mutant", "full")
CUTS = tuple(itertools.product((16, 100, 1000, 4000), (5, 50, 200))) + ((100, 0),)


def load(cases, radii):
    archive = REPORT / "features.json.gz"
    if digest(archive) != read(REPORT / "summary.json")["feature_matrix_sha256"]:
        raise ValueError("Frozen static features or outcomes changed")
    with gzip.open(archive) as stream:
        frozen = json.load(stream)
    data = {}
    matrix = defaultdict(dict)
    usage = defaultdict(lambda: defaultdict(int))
    threads = set()

    def answer(path, account):
        receipt = read(RUN / "answers" / (path + ".json"))
        audit(receipt["events"])
        thread = next(e["thread_id"] for e in receipt["events"] if e["type"] == "thread.started")
        if thread in threads:
            raise ValueError("A session supplied two answers")
        threads.add(thread)
        usage[account]["calls"] += 1
        usage[account]["worker_seconds"] += receipt["seconds"]
        for field, value in receipt["usage"].items():
            usage[account][field] += value
        return receipt["answer"]

    for case in cases:
        uid = case["post"]
        row = frozen[uid]
        static = np.asarray(row["static"], dtype=np.float32)
        data[uid] = dict(case=case, ids=np.asarray(row["ids"]), y=np.asarray(row["confirmed_labels"]),
                         distance=static[:, 0])
        matrix["static", ""][uid] = static
        commit = answer("commit/" + uid, "commit")
        with_commit = np.column_stack((static, np.tile(vector(commit, COMMIT_FEATURES), (len(static), 1))))
        matrix["commit", ""][uid] = with_commit
        aliases = read(RUN / "mapping" / (uid + ".json"))
        for radius in radii:
            labels = {}
            for offset in range(0, len(static), 24):
                name = f"r{radius}/{uid}-{offset:04}"
                packet = read(RUN / "packets" / (name + ".json"))
                values = normalize(answer(name, f"r{radius}"), packet)
                for alias, fields in values.items():
                    original = aliases[alias]
                    if original in labels:
                        raise ValueError(f"Duplicate label for {original}")
                    labels[original] = fields
            if set(labels) != set(row["ids"]):
                raise ValueError(f"Incomplete candidate coverage for {uid}, r{radius}")
            category = np.asarray([labels[k] for k in row["ids"]])
            parts = [np.eye(len(choices), dtype=np.float32)[category[:, i]]
                     for i, choices in enumerate(MUTANT_FEATURES.values())]
            matrix["mutant", radius][uid] = np.column_stack((static, *parts))
            matrix["full", radius][uid] = np.column_stack((with_commit, *parts))
    return data, matrix, usage


def fit_path(data, xs, older, targets, params, cuts):
    depth, rate, weight = params
    if params == FIXED[:3] and cuts == (FIXED[3:],):
        return fit_predict(data, xs, older, targets, depth, cuts)

    def join(commits):
        y = np.concatenate([data[u]["y"] for u in commits])
        x = np.concatenate([xs[u] for u in commits])
        return x[y >= 0], y[y >= 0]

    x, y = join(older)
    if len(set(y)) < 2:
        return {cut: (np.concatenate([-data[u]["distance"] for u in targets]), 0, "distance")
                for cut in cuts}
    valid = None
    for i in range(len(older) - 1, 0, -1):
        xt, yt = join(older[:i])
        xv, yv = join(older[i:])
        if len(set(yt)) == len(set(yv)) == 2:
            x, y, valid = xt, yt, (xv, yv)
            break
    ratio = float(np.sum(y == 0) / np.sum(y == 1))
    scale = {"one": 1, "sqrt": math.sqrt(ratio), "ratio": ratio}[weight]
    model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="aucpr", max_depth=depth,
                              learning_rate=rate, scale_pos_weight=scale, random_state=2021,
                              n_estimators=max(n for n, _ in cuts), tree_method="hist", n_jobs=1,
                              early_stopping_rounds=(max(p for _, p in cuts) or None) if valid is not None else None)
    model.fit(x, y, eval_set=[valid] if valid is not None else None, verbose=False)
    curve = model.evals_result()["validation_0"]["aucpr"] if valid is not None else None
    target = np.concatenate([xs[u] for u in targets])
    predictions, result = {}, {}
    for n, patience in cuts:
        rounds = early_rounds(curve, n, patience) if curve is not None and patience else n
        if rounds not in predictions:
            predictions[rounds] = model.predict_proba(target, iteration_range=(0, rounds))[:, 1]
        result[n, patience] = (predictions[rounds], rounds, "early_stop" if curve is not None and patience else "fixed")
    return result


def ranking_row(case, scores):
    row = score(case, scores)
    order = np.lexsort((case["ids"], case["distance"], -scores))
    row["other_budgets"] = {str(k): {
        "selected": min(k, len(order)),
        "hits": int(np.sum(case["y"][order[:k]] == 1)),
        "unknown_selected": int(np.sum(case["y"][order[:k]] < 0)),
        "candidates": row["candidates"], "positives": row["positives"], "unknown": row["unknown"],
    } for k in (5, 20)}
    return row


def other_metrics(rows):
    return {k: metrics([row["other_budgets"][k] for row in rows]) for k in ("5", "20")}



def evaluate(data, matrix, folds, specs):
    jobs = [(arm, params, cuts, older, targets) for arm, params, cuts in specs for older, targets in folds]

    def one(job):
        arm, params, cuts, older, targets = job
        results = fit_path(data, matrix[arm], older, targets, params, cuts)
        scored = {}
        for cut, (scores, rounds, rule) in results.items():
            offset = 0
            rows = []
            for uid in targets:
                end = offset + len(data[uid]["ids"])
                rows.append(dict(**ranking_row(data[uid], scores[offset:end]), rounds=rounds, rule=rule))
                offset = end
            scored[arm, (*params, *cut)] = rows
        return scored

    table = defaultdict(list)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for out in pool.map(one, jobs):
            for cfg, rows in out.items():
                table[cfg].extend(rows)
    return table


def hits_key(rows):
    return -sum(row["hits"] for row in rows), -sum(row["hits"] > 0 for row in rows)


def fixed_specs(arms):
    return [(arm, FIXED[:3], (FIXED[3:],)) for arm in arms]


def score_dev(cases, data, matrix, usage, tune):
    folds = list(stage_groups(cases, "development"))
    table = evaluate(data, matrix, folds, fixed_specs(matrix))
    original = min((cfg for cfg in table if cfg[0][0] == "full"),
                   key=lambda cfg: (*hits_key(table[cfg]), usage[f"r{cfg[0][1]}"]["input_tokens"], cfg))
    if tune:
        full = sorted((cfg for cfg in table if cfg[0][0] == "full"),
                      key=lambda cfg: (*hits_key(table[cfg]), usage[f"r{cfg[0][1]}"]["input_tokens"], cfg))
        alternative = next((cfg[0] for cfg in full if cfg[0] != ("full", "6")), original[0])
        arms = {("static", ""), ("commit", ""), ("full", "6"), alternative, original[0], ("mutant", original[0][1])}
        history = []
        for project in PROJECTS:
            ids = [c["post"] for c in cases if c["split"] == "history" and c["project"] == project]
            for i in range(1, len(ids)):
                classes = set(np.concatenate([data[k]["y"] for k in ids[:i]])) - {-1}
                if classes == {0, 1}:
                    history.append((ids[:i], ids[i:i + 1]))
        positives = sum(np.sum(data[k]["y"] == 1) for _, future in history for k in future)
        if positives:
            params = tuple(itertools.product((1, 3, 6, 12), (.03, .1, .3), ("one", "sqrt", "ratio")))
            internal = evaluate(data, matrix, history, [(arm, par, CUTS) for arm in arms for par in params])
            shortlist = []
            for arm in arms:
                cfg = min((cfg for cfg in internal if cfg[0] == arm),
                          key=lambda cfg: (*hits_key(internal[cfg]), cfg[1]))
                shortlist.append((arm, cfg[1][:3], (cfg[1][3:],)))
            for cfg, rows in evaluate(data, matrix, folds, shortlist).items():
                table[cfg] = rows
            save(RUN / "internal-grid.json", [dict(arm=arm, hyperparams=hp, metrics=metrics(rows))
                                              for (arm, hp), rows in internal.items()])
        else:
            print("No confirmed positives in valid internal history folds. Using the frozen hyperparameters.")
    def input_cost(arm):
        mode, policy = arm
        if mode == "static":
            return 0
        return usage["commit"]["input_tokens"] + (usage[f"r{policy}"]["input_tokens"] if policy else 0)

    ranked = sorted(table, key=lambda cfg: (*hits_key(table[cfg]), input_cost(cfg[0]),
                    cfg[0][0] != "static", cfg))
    report = [dict(arm=arm, hyperparams=hp, metrics=metrics(table[arm, hp]), other_budgets=other_metrics(table[arm, hp]), cases=table[arm, hp])
              for arm, hp in ranked]
    baseline = [ranking_row(data[uid], -data[uid]["distance"]) for _, future in folds for uid in future]
    omission = {}
    full = [cfg for cfg in ranked if cfg[0][0] == "full" and cfg[1] == FIXED]
    for row in baseline:
        uid = row["post"]
        order = sorted(full, key=lambda cfg: (*hits_key([r for r in table[cfg] if r["post"] != uid]),
                       usage[f"r{cfg[0][1]}"]["input_tokens"], cfg))
        omission[uid] = dict(winner=order[0][0], hits={str(cfg[0][1]): sum(
            r["hits"] for r in table[cfg] if r["post"] != uid) for cfg in full})
    save(RUN / "development.json", dict(results=report, distance=metrics(baseline), distance_other_budgets=other_metrics(baseline), usage=usage,
                                      winner=report[0], best_full=original, leave_one_commit_out=omission))
    for row in report:
        print(row["arm"], row["hyperparams"], row["metrics"]["hits"], "/", row["metrics"]["selected"])



def lock_and_score_holdout(cases, data, matrix, usage, lock):
    rows = evaluate(data, matrix, list(stage_groups(cases, "holdout")),
                    [(tuple(arm), tuple(hp[:3]), (tuple(hp[3:]),)) for arm, hp in lock["methods"]])
    results = []
    for (arm, hp), cases_rows in rows.items():
        results.append(dict(arm=arm, hyperparams=hp, metrics=metrics(cases_rows), cases=cases_rows, other_budgets=other_metrics(cases_rows),
                            projects={p: metrics([r for r in cases_rows if r["project"] == p])
                                      for p in PROJECTS}))
    baseline = [ranking_row(data[c["post"]], -data[c["post"]]["distance"])
                for c in cases if c["split"] == "holdout"]
    distance = {row["post"]: row["hits"] for row in baseline}
    for method in results:
        differences = [row["hits"] - distance[row["post"]] for row in method["cases"]]
        method["vs_distance"] = dict(wins=sum(d > 0 for d in differences),
                                     ties=sum(d == 0 for d in differences), losses=sum(d < 0 for d in differences))
    save(RUN / "holdout.json", dict(lock=lock, results=results, distance=metrics(baseline),
                                   distance_other_budgets=other_metrics(baseline), usage=usage))
    for row in results:
        print(row["arm"], row["hyperparams"], row["metrics"]["hits"], "/", row["metrics"]["selected"])


def write_lock(radii=None):
    target = RUN / "locked.json"
    if target.exists():
        raise ValueError("Holdout configuration is already locked")
    report = read(RUN / "development.json")
    methods = [(tuple(row["arm"]), tuple(row["hyperparams"])) for row in report["results"]]
    if radii is not None:
        methods = [cfg for cfg in methods if cfg[0][1] in ("", *radii)]
    selected = [methods[0]]
    for mode in ("static", "commit", "full"):
        selected.append(next(cfg for cfg in methods if cfg[0][0] == mode))
    selected.append((next(cfg[0] for cfg in selected if cfg[0][0] == "full"), FIXED))
    selected.extend([(("static", ""), FIXED), (("commit", ""), FIXED)])
    locked = list(dict.fromkeys(selected))
    save(target, dict(methods=locked, radii=sorted({arm[1] for arm, _ in locked} - {""}),
                      development=report["winner"]["metrics"]))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radii", type=context_policy, nargs="+")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    if args.lock:
        write_lock(args.radii)
        return
    if args.holdout:
        lock = read(RUN / "locked.json")
        cases = cohorts()
        data, matrix, usage = load(cases, lock["radii"])
        lock_and_score_holdout(cases, data, matrix, usage, lock)
        return
    if not args.radii:
        parser.error("--radii is required for development scoring")
    cases = [case for case in cohorts() if case["split"] != "holdout"]
    data, matrix, usage = load(cases, args.radii)
    score_dev(cases, data, matrix, usage, args.tune)


if __name__ == "__main__":
    main()
