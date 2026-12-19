"""Export the frozen 50 cases and rank them with the original MuDelta-style trainer."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from cohort_data import CACHE, PORTABLE, read
from ours.evaluation.mudelta import InsufficientHistory, read_rows, train

DEFAULT_OUTPUT = CACHE / "xgb-input-50"
MODES = ("static", "qwen8", "sol")
CUTOFFS = (5, 10, 20, 50)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


def export(output):
    from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
    from run_proposal_50 import references
    from sweep_qwen8b_ablation import STATIC_COLUMNS, candidate_static

    if not (PORTABLE / "cohort.json").is_file():
        raise SystemExit("Run python3 datasets/setup_50.py first.")
    manifest = read(PORTABLE / "cohort.json")
    archive = CACHE.parents[2] / "datasets/cohort-50/llm-features.json.gz"
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        semantics = json.load(stream)
    fields = COMMIT_FEATURES | MUTANT_FEATURES
    if (semantics["observation_sha256"] != manifest["archive"]["sha256"]
            or semantics["fields"] != list(fields)
            or set(semantics["models"]) != set(MODES) - {"static"}
            or any(set(group) != {case["post"] for case in manifest["cases"]}
                   for group in semantics["models"].values())):
        raise ValueError("Semantic features do not match the frozen cohort")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit(f"Output already exists: {output}. Choose a new --output directory.")
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "export"
        for folder in (*MODES, "sites"):
            (stage / folder).mkdir(parents=True)
        commits = []
        for case in manifest["cases"]:
            uid = case["post"]
            folder = PORTABLE / case["path"]
            plan, _, _, post, truth = references(dict(case, path=folder, portable=True))
            if truth != read(folder / "labels.json"):
                raise ValueError(f"Stored test witnesses differ for {uid}")
            commits.append(dict(id=uid, revision=uid, parent=plan["pre"], timestamp=case["date"],
                                project=case["project"], case=case["case"], fault_revealing_tests=[]))

            candidates = plan["candidates"]
            cached = {name: group[uid] for name, group in semantics["models"].items()}
            if any(set(group) != set(truth) for group in cached.values()):
                raise ValueError(f"Semantic candidate IDs differ for {uid}")

            datasets = {name: [] for name in MODES}
            sites = []
            for site, features in zip(candidates, candidate_static(case, plan), strict=True):
                mid = site["id"]
                outcomes = post["mutants"][mid]["outcomes"]
                kills = sorted(test for test, value in outcomes.items()
                               if value != post["original"][test])
                evidence = sorted(truth[mid]["witnesses"])
                if not set(evidence).issubset(kills):
                    raise ValueError(f"Relevance witness lacks a stable kill for {uid}/{mid}")
                static = dict(zip(STATIC_COLUMNS, map(int, features), strict=True))
                row = dict(id=mid, in_changed_component=True, relevant=truth[mid]["relevant"],
                           kills=kills, relevance_evidence=evidence,
                           source_distance=site["distance"], features=static)
                datasets["static"].append(row)
                sites.append(dict(id=mid, path=site["file"], line=site["line"],
                                  column=site["column"], original=site["original"],
                                  replacement=site["replacement"]))
                for name, group in cached.items():
                    extra = {}
                    for (field, choices), value in zip(fields.items(), group[mid], strict=True):
                        if value not in choices:
                            raise ValueError(f"Unexpected {name} value for {uid}/{mid}/{field}")
                        extra.update({f"llm_{field}_{choice}": int(choice == value) for choice in choices})
                    datasets[name].append(dict(row, features=static | extra))

            for name, rows in datasets.items():
                write_rows(stage / name / f"{uid}.jsonl", rows)
            write_rows(stage / "sites" / f"{uid}.jsonl", sites)
        for name in MODES:
            write_json(stage / name / "commits.json", commits)
        stage.rename(output)
    print(f"Exported {len(commits)} commits and {manifest['candidates']:,} candidates to {output}")


def summarize(cases):
    confirmed = sum(case["confirmed"] for case in cases)
    hits = {f"R@{k}": sum(case["hits"][f"R@{k}"] for case in cases) for k in CUTOFFS}
    return {
        "commits": len(cases),
        "candidates": sum(case["candidates"] for case in cases),
        "confirmed": confirmed,
        "distance_fallback_commits": sum(case["fallback"] is not None for case in cases),
        "hits": hits,
        "recall": {metric: value / confirmed if confirmed else None for metric, value in hits.items()},
    }


def score(dataset, seed, patience, min_child_weight):
    start = perf_counter()
    history = defaultdict(list)
    details = []
    commits = sorted(read(dataset / "commits.json"), key=lambda commit: (commit["timestamp"], commit["id"]))
    for commit in commits:
        project = commit["project"]
        earlier = [case for case in history[project] if case["timestamp"] < commit["timestamp"]]
        rows = list(read_rows(dataset / f'{commit["id"]}.jsonl'))
        fallback = None
        try:
            predict, training = train(dataset, earlier, seed, patience, CACHE / "tools",
                                      min_child_weight=min_child_weight, stratify=True)
            scores = predict(rows)
        except InsufficientHistory as error:
            scores = [0] * len(rows)
            training = None
            fallback = str(error)
        ordered = sorted(zip(scores, rows, strict=True),
                         key=lambda item: (-item[0], item[1]["source_distance"], item[1]["id"]))
        relevant = [row["relevant"] is True for _, row in ordered]
        details.append(dict(id=commit["id"], case=commit["case"], project=project,
                            candidates=len(rows), confirmed=sum(relevant), fallback=fallback,
                            history=[case["id"] for case in earlier], training=training,
                            hits={f"R@{k}": sum(relevant[:k]) for k in CUTOFFS},
                            ranking=[row["id"] for _, row in ordered]))
        history[project].append(commit)
    return {
        "mode": dataset.name,
        "seed": seed,
        "patience": patience,
        "min_child_weight": min_child_weight,
        "elapsed_seconds": perf_counter() - start,
        "all": summarize(details),
        "projects": {name: summarize([case for case in details if case["project"] == name])
                     for name in history},
        "cases": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    convert = actions.add_parser("export")
    convert.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    evaluate = actions.add_parser("score")
    evaluate.add_argument("dataset", type=Path, help="Exported static, qwen8, or sol directory")
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--patience", type=int, default=50)
    evaluate.add_argument("--min-child-weight", type=float, default=1)
    args = parser.parse_args()
    if args.action == "export":
        export(args.output)
    else:
        print(json.dumps(score(args.dataset, args.seed, args.patience, args.min_child_weight), indent=2))


if __name__ == "__main__":
    main()
