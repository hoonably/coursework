"""Select cached GPT-6.2 Sol and source-static features on chronological development commits."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
from hashlib import file_digest
from itertools import combinations
import json
from pathlib import Path
from statistics import fmean
import sys
import tarfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier, __version__ as xgboost_version

from cohort_data import CACHE, read, save
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
from static_features import STATIC_COLUMNS, candidate_static


REPO = CACHE.parents[2]
DATA = REPO / "datasets"
FIELDS = COMMIT_FEATURES | MUTANT_FEATURES
STATIC_GROUPS = {
    "ast": tuple(name for name in STATIC_COLUMNS if name.startswith(("Ast", "TypeAstParent"))),
    "mutant_type": tuple(name for name in STATIC_COLUMNS if name.startswith("TypeMutant_")),
    "local_mutants": ("Complexity", "NumTieDeps"),
    "change_interaction": ("NumHunks", "MutantOnModification", "NumConditional", "ChangesCondition"),
}
ALL_STATIC = tuple(STATIC_GROUPS)
ALL_SEMANTIC = tuple(FIELDS)
REPEATS = 100
MIN_CHILD_WEIGHTS = (1.0, 0.5, 0.25)


def subsets(names):
    return [subset for size in range(len(names) + 1) for subset in combinations(names, size)]


def source_repositories(directory):
    sys.path.insert(0, str(DATA))
    from setup_50 import install_repo

    projects = {
        "coreutils-18": "coreutils-18",
        "commons-csv-16": "commons-csv-16",
        "commons-cli-expansion": "commons-cli-16",
    }
    repos = {name: directory / name / "source.git" for name in projects}
    for name, repo in repos.items():
        install_repo(DATA / projects[name], repo)
    return repos


def load_cases(source_dir):
    dataset = DATA / "cohort-50"
    manifest = read(dataset / "manifest.json")
    archive = dataset / manifest["archive"]["path"]
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with gzip.open(dataset / "llm-features.json.gz", "rt", encoding="utf-8") as stream:
        cached = json.load(stream)
    if digest != manifest["archive"]["sha256"] or digest != cached["observation_sha256"]:
        raise ValueError("Observation archive and semantic cache checksums disagree")
    semantic = cached["models"]["sol"]
    if cached["fields"] != list(FIELDS) or set(semantic) != {r["post"] for r in manifest["cases"]}:
        raise ValueError("Semantic cache schema or commit IDs differ from the frozen cohort")
    repos = source_repositories(source_dir)
    cases = []
    with tarfile.open(archive) as bundle:
        for case in manifest["cases"]:
            uid = case["post"]
            folder = case["path"]
            def load(name):
                with bundle.extractfile(f"{folder}/{name}") as stream:
                    return json.load(stream)

            plan = load("plan.json")
            truth = load("labels.json")
            ids = [site["id"] for site in plan["candidates"]]
            if (len(ids) != case["size"] or len(set(ids)) != len(ids)
                    or set(ids) != truth.keys() or truth.keys() != semantic[uid].keys()
                    or plan["post"] != uid
                    or any(row["relevant"] is not None and type(row["relevant"]) is not bool
                           for row in truth.values())):
                raise ValueError(f"Inconsistent relevance labels, candidate IDs, or semantic data at {uid}")
            static = candidate_static(case, plan, repos[case["project"]])
            one_hot = []
            for mid in ids:
                values = list(zip(FIELDS.items(), semantic[uid][mid], strict=True))
                if any(value not in choices for (_, choices), value in values):
                    raise ValueError(f"Unknown semantic category at {uid}/{mid}")
                one_hot.append([value == choice for (_, choices), value in values for choice in choices])
            cases.append(dict(case, labels=[truth[mid]["relevant"] for mid in ids],
                              matrix=np.column_stack((static, np.asarray(one_hot, dtype=np.float32)))))
    if (sum(len(case["labels"]) for case in cases) != manifest["candidates"]
            or sum(value is True for case in cases for value in case["labels"]) != manifest["confirmed"]):
        raise ValueError("Loaded totals differ from the frozen cohort")
    return cases, digest


def split_cases(cases):
    projects = defaultdict(list)
    for case in cases:
        projects[case["project"]].append(case)
    splits = defaultdict(list)
    for project, project_cases in projects.items():
        ordered = sorted(project_cases, key=lambda case: (case["date"], case["post"]))
        dates = defaultdict(list)
        for i, case in enumerate(ordered):
            # Commons CLI expansion uses the same boundaries as the pinned C/CSV splits.
            default = ("history" if i < len(ordered) // 2 else
                       "development" if i < len(ordered) - (len(ordered) + 4) // 5 else "holdout")
            split = case.get("split", default)
            splits[split].append(case)
            dates[split].append(case["date"])
        for left, right in (("history", "development"), ("development", "holdout")):
            if not dates[left] or not dates[right] or max(dates[left]) >= min(dates[right]):
                raise ValueError(f"Non-chronological or empty project splits: {project}")
    return [splits[key] for key in ("history", "development", "holdout")]


def assemble(cases):
    values = [value for case in cases for value in case["labels"]]
    known = np.array([value is not None for value in values])
    y = np.array([value is True for value in values], dtype=np.uint8)
    if len(np.unique(y[known])) != 2:
        raise ValueError("Each split must contain both confirmed relevance classes")
    return np.concatenate([case["matrix"] for case in cases]), y, known


def feature_indices(semantic, static):
    chosen = {name for group in static for name in STATIC_GROUPS[group]}
    idx = [i for i, name in enumerate(STATIC_COLUMNS) if name in chosen]
    offset = len(STATIC_COLUMNS)
    for name, values in FIELDS.items():
        if name in semantic:
            idx.extend(range(offset, offset + len(values)))
        offset += len(values)
    return idx


def geometric_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    geometric = np.sqrt(tpr * (1 - fpr))
    # ROC thresholds descend, so ties go to the higher threshold.
    index = 1 + np.argmax(geometric[1:])
    return float(thresholds[index]), float(geometric[index])


def classifier_metrics(y, scores, threshold):
    predicted = scores >= threshold
    tp = int(y[predicted].sum())
    predicted_positive = int(predicted.sum())
    positive = int(y.sum())
    return dict(precision=tp / max(predicted_positive, 1), recall=tp / positive,
                f1=2 * tp / (predicted_positive + positive),
                average_precision=float(average_precision_score(y, scores)),
                roc_auc=float(roc_auc_score(y, scores)), predicted_positive=predicted_positive,
                true_positive=tp)


def fit(train, development, semantic, static, min_child_weight, seed):
    cols = feature_indices(semantic, static)
    x, y, known = train
    dx, dy, dk = development
    model = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", n_estimators=3000,
                          max_depth=10, tree_method="hist", n_jobs=1, random_state=seed,
                          min_child_weight=min_child_weight, early_stopping_rounds=50)
    model.fit(x[known][:, cols], y[known], eval_set=[(dx[dk][:, cols], dy[dk])], verbose=False)
    scores = model.predict_proba(dx[dk][:, cols])[:, 1]
    threshold, gmean = geometric_threshold(dy[dk], scores)
    valid = classifier_metrics(dy[dk], scores, threshold)
    return dict(semantic=list(semantic), static=list(static), min_child_weight=min_child_weight,
                feature_columns=len(cols),
                threshold=threshold, validation_gmean=gmean, development=valid,
                boosting_rounds=model.best_iteration + 1), model


def random_classifier(development, holdout, seed):
    rng = np.random.default_rng(seed)
    _, dy, dk = development
    _, y, known = holdout
    runs = []
    for _ in range(REPEATS):
        threshold, _ = geometric_threshold(dy[dk], rng.random(dk.sum()))
        runs.append(dict(threshold=threshold, **classifier_metrics(y[known], rng.random(known.sum()), threshold)))
    return {key: fmean(run[key] for run in runs) for key in runs[0]}


def sweep_weight(fit_features, min_child_weight):
    outcomes = {}
    static_subsets = subsets(ALL_STATIC)
    for semantic in subsets(ALL_SEMANTIC):
        for static in static_subsets:
            if semantic or static:
                config = (semantic, static, min_child_weight)
                outcomes[config], _ = fit_features(*config)
        if len(outcomes) % 512 == 511 or len(outcomes) == 2047:
            print(f"min_child_weight={min_child_weight:g}: scored {len(outcomes)} configurations.", flush=True)
    return outcomes


def run(cases, digest, seed):
    train_cases, development_cases, holdout_cases = split_cases(cases)
    train, development, holdout = (assemble(split) for split in (train_cases, development_cases, holdout_cases))
    fit_features = partial(fit, train, development, seed=seed)
    outcomes = {}
    with ThreadPoolExecutor(max_workers=len(MIN_CHILD_WEIGHTS)) as executor:
        for results in executor.map(partial(sweep_weight, fit_features), MIN_CHILD_WEIGHTS):
            outcomes.update(results)

    def order(config):
        outcome = outcomes[config]
        return (-outcome["development"]["f1"], -outcome["development"]["average_precision"],
                -outcome["validation_gmean"], outcome["feature_columns"], -config[2], config)

    best = min(outcomes, key=order)
    best_semantic = min((config for config in outcomes if not config[1]), key=order)
    best_augmented = min((config for config in outcomes if config[0] and config[1]), key=order)
    best_static = min((config for config in outcomes if not config[0]), key=order)
    best_full_static = min((config for config in outcomes if config[0:2] == ((), ALL_STATIC)), key=order)
    winners_by_weight = {
        f"selected_weight_{weight:g}": min((config for config in outcomes if config[2] == weight), key=order)
        for weight in MIN_CHILD_WEIGHTS
    }
    x, y, known = holdout
    tests = {}
    test_configs = {
        "static_only": ((), ALL_STATIC, 1.0),
        "static_only_tuned": best_full_static,
        "best_static_subset": best_static,
        "all_semantic_only": (ALL_SEMANTIC, (), 1.0),
        "all_semantic_and_static": (ALL_SEMANTIC, ALL_STATIC, 1.0),
        "best_semantic_only": best_semantic,
        "best_semantic_and_static": best_augmented,
        "selected": best,
    } | winners_by_weight
    evaluated = {}
    for name, config in test_configs.items():
        if config not in evaluated:
            outcome, model = fit_features(*config)
            scores = model.predict_proba(x[:, feature_indices(*config[:2])])[:, 1]
            evaluated[config] = dict(outcome, holdout=classifier_metrics(y[known], scores[known], outcome["threshold"]))
        tests[name] = evaluated[config]
    tests["random"] = dict(holdout=random_classifier(development, holdout, seed))
    split_report = {}
    for name, split, (_, y, known) in zip(("train", "development", "holdout"),
                                          (train_cases, development_cases, holdout_cases),
                                          (train, development, holdout), strict=True):
        split_report[name] = dict(commits=[{key: case[key] for key in ("project", "case", "post")} for case in split],
                                  candidates=len(y), positive=int(y.sum()), unknown=int((~known).sum()))
    return dict(seed=seed, xgboost=xgboost_version, observation_sha256=digest,
                selection="development F1 at the G-mean threshold, then average precision, G-mean, fewer columns, and higher min_child_weight",
                min_child_weights=MIN_CHILD_WEIGHTS, random_repetitions=REPEATS, splits=split_report,
                static_groups=STATIC_GROUPS, methods=tests, ablation=[outcomes[config] for config in sorted(outcomes, key=order)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sources", type=Path, default=CACHE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    cases, digest = load_cases(args.sources)
    print(f"Loaded {len(cases)} commits with matched static and semantic features.", flush=True)
    result = run(cases, digest, args.seed)
    save(args.output, result)
    print(f"Wrote {len(result['ablation'])} development configurations to {args.output}", flush=True)


if __name__ == "__main__":
    main()
