"""Summarize the ablation and select configurations with strictly earlier validation commits."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from sweep_qwen8b_ablation import ALL, COMMIT, CUTOFFS, FIELDS, MODELS, REPO, ROOT, STATIC_COLUMNS
from sweep_qwen8b_ablation import groups, make_config, read, save

OUTPUT = REPO / "docs/final-evaluation/qwen8b-ablation"
REFERENCE = make_config("compact", ALL, 1, 6, 100, 50)


def names(mask):
    return [field for bit, field in enumerate(FIELDS) if mask & (1 << bit)]


def config_key(config):
    return tuple(config[k] for k in REFERENCE)


def describe(config):
    selected = names(config["mask"])
    return (f'{config["static"]}, ' + (", ".join(selected) if selected else "의미 특성 없음") +
            f', weight {config["min_child_weight"]:g}, depth {config["depth"]}, '
            f'trees {config["max_trees"]}, patience {config["patience"]}')


def gather(input_dir, shards):
    protocols = [input_dir / f"worker-{i}" / "protocol.json" for i in range(shards)]
    expected = groups()
    config_rows = {}
    first = read(protocols[0])
    timings = []
    for shard, path in enumerate(protocols):
        metadata = read(path)
        completion = read(path.with_name("completed.json"))
        timings.append(completion)
        if (metadata["cases"] != first["cases"] or metadata["baseline"] != first["baseline"]
                or metadata.get("model") != first.get("model")):
            raise ValueError("Worker cohort differs")
        jobs = expected[shard::shards]
        if completion["groups"] != len(jobs):
            raise ValueError("Incomplete GPU shard")
        for i, (static, mask, weight, depth, limits) in enumerate(jobs):
            records = read(path.with_name(f"{i:04}.json"))
            if len(records) != len(limits):
                raise ValueError("Worker configuration coverage differs")
            for (actual, ranks), (cap, patience) in zip(records, limits, strict=True):
                target = make_config(static, mask, weight, depth, cap, patience)
                key = config_key(actual)
                if actual != target or key in config_rows or len(ranks) != 50:
                    raise ValueError("Invalid or duplicate configuration result")
                config_rows[key] = actual, ranks
    published = read(REPO / "docs/final-evaluation/all-methods.json")
    cases = first["cases"]
    baseline = [first["baseline"][c["post"]] for c in cases]
    for _, ranks in config_rows.values():
        if any(len(r) != len(b) for r, b in zip(ranks, baseline, strict=True)):
            raise ValueError("Evaluation denominators differ")
    return cases, baseline, published, list(config_rows.values()), timings, first.get("model", "qwen8")


def metrics(ranks, indices):
    by_commit = [ranks[i] for i in indices]
    positives = [rank for row in by_commit for rank in row]
    counts = np.bincount(np.minimum(51, positives).astype(np.int64), minlength=52)
    hits = np.cumsum(counts)[:51].tolist()
    curve = [n / len(positives) for n in hits] if positives else [None] * 51
    macro_areas = [sum(max(0, 51-rank) for rank in row) / (50 * len(row)) for row in by_commit if row]
    return dict(commits=len(indices), positive_commits=len(macro_areas), positives=len(positives),
                hits={str(k): hits[k] for k in CUTOFFS}, recall=curve,
                mean_recall_1_to_50=float(np.mean(curve[1:])) if positives else None,
                macro_mean_recall_1_to_50=float(np.mean(macro_areas)) if macro_areas else None)


def objective_array(ranks):
    # Column sums are computed only over the earlier development commits.
    return np.asarray([[sum(max(0, 51-rank) for rank in r) / (50 * len(r)) if r else 0,
                        sum(rank <= 20 for rank in r) / len(r) if r else 0,
                        sum(rank <= 10 for rank in r) / len(r) if r else 0]
                       for r in ranks])


def preference(config):
    mask = config["mask"]
    cost = 2 if mask & (ALL ^ COMMIT) else 1 if mask else 0
    return (cost, mask.bit_count(), config["static"] == "combined", config["depth"],
            config["max_trees"], abs(config["min_child_weight"] - 1), config["patience"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    cases, baseline, published, results, timings, model = gather(args.input, args.shards)
    label, model_xgb, direct = MODELS[model]
    reference_key = f"published_{model_xgb}"
    direct_key = "sol_direct" if model == "sol" else "qwen_direct"
    backend = timings[0]["device"]
    result_map = {config_key(config): ranks for config, ranks in results}
    projects = tuple(dict.fromkeys(c["project"] for c in cases))
    last = set()
    for project in projects:
        last.update(sorted((i for i,c in enumerate(cases) if c["project"] == project),
                           key=lambda i: (int(cases[i]["date"]), cases[i]["post"]))[-4:])
    all_idx = list(range(len(cases)))
    dev = [i for i in all_idx if i not in last and baseline[i]]
    latest = sorted(last)
    windows = dict(all=all_idx, latest=latest, development=dev)
    windows.update({p: [i for i,c in enumerate(cases) if c["project"] == p] for p in projects})
    objectives = np.stack([objective_array(ranks) for _, ranks in results])
    preferences = [preference(c) for c, _ in results]
    keys = [config_key(c) for c, _ in results]
    tie_order = np.empty(len(results), dtype=np.int64)
    tie_order[sorted(range(len(results)), key=lambda i: (preferences[i], keys[i]))] = np.arange(len(results))
    masks = np.asarray([c["mask"] for c, _ in results])
    static = np.asarray([c["static"] for c, _ in results])
    arms = {
        "tuned_all": np.ones(len(results), dtype=bool),
        "tuned_existing_static_only": (static == "compact") & (masks == 0),
        "tuned_mudelta_static_only": (static == "mudelta_subset") & (masks == 0),
        "tuned_combined_static_only": (static == "combined") & (masks == 0),
        "tuned_existing_plus_semantics": (static == "compact") & (masks > 0),
        "tuned_combined_plus_semantics": (static == "combined") & (masks > 0),
    }

    @lru_cache(maxsize=None)
    def ranking(eligible):
        scores = -np.round(objectives[:, eligible, :].sum(axis=1), 12)
        return np.lexsort((tie_order, scores[:, 2], scores[:, 1], scores[:, 0]))

    def pick(eligible, mask):
        order = ranking(tuple(eligible))
        return int(order[mask[order]][0])

    def summarize(ranks):
        return {key: metrics(ranks, indices) for key, indices in windows.items()}

    fixed = {reference_key: baseline}
    for key, method in (("change_line_distance", "distance"), ("published_static_xgb", "static_xgb"),
                        (direct_key, direct)):
        mapped = {r["post"]: r["positive_ranks"]
                  for r in published["methods"][method]["combined"]["rows"]}
        fixed[key] = [mapped[c["post"]] for c in cases]

    scores = {key: summarize(ranks) for key, ranks in fixed.items()}
    gpu_reference = result_map[config_key(REFERENCE)]
    scores["gpu_reference"] = summarize(gpu_reference)
    choices, frozen = {}, {}
    for arm, mask in arms.items():
        ranks = []
        configs = []
        frozen_i = pick(dev, mask)
        config, frozen_ranks = results[frozen_i]
        frozen[arm] = dict(config=config, retained_fields=names(config["mask"]),
                           metrics=summarize(frozen_ranks))
        for i, target in enumerate(cases):
            eligible = [j for j in dev if int(cases[j]["date"]) < int(target["date"])]
            idx = pick(eligible, mask) if eligible else None
            if idx is None:
                ranks.append(fixed["change_line_distance"][i])
                used = None
            else:
                used, predicted = results[idx]
                ranks.append(predicted[i])
            configs.append(dict(target=target["post"], config=used, prior_validation_commits=[cases[j]["post"] for j in eligible]))
        choices[arm] = configs
        scores[arm] = summarize(ranks)

    diagnostics = {}
    for feature_set in ("compact", "mudelta_subset", "combined"):
        for mask in {0, COMMIT, ALL ^ COMMIT, ALL, *(ALL ^ (1 << i) for i in range(len(FIELDS)))}:
            config = make_config(feature_set, mask, 1, 6, 100, 50)
            diagnostics[f"{feature_set}:{mask}"] = dict(config=config, retained_fields=names(mask),
                                                        metrics=summarize(result_map[config_key(config)]))
    weights = {}
    for weight in sorted({c["min_child_weight"] for c,_ in results}):
        config = make_config("compact", ALL, weight, 6, 100, 50)
        weights[str(weight)] = summarize(result_map[config_key(config)])
    cpu_path = ROOT / "cpu-controls.json"
    if backend == "cpu":
        cpu_controls = {key: ranks for key, ranks in result_map.items()
                        if key[1] in (0, ALL) and key[3:] == (6, 100, 50)}
    elif model == "qwen8" and cpu_path.is_file():
        cpu_controls = {config_key(config): ranks for config, ranks in read(cpu_path)}
    else:
        cpu_controls = {}
    paired_cpu = {f"{config['static']}:{config['mask']}:{config['min_child_weight']}":
                  dict(config=config, metrics=summarize(cpu_controls[key]))
                  for key in cpu_controls
                  for config in (dict(zip(REFERENCE, key, strict=True)),)}

    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "results.json", dict(
        cases=50, candidates=4007, positives=76, configurations=len(results), model=label,
        backend=backend,
        static_columns=STATIC_COLUMNS, semantic_fields=FIELDS, timings=timings, metrics=scores,
        config_selection="Maximize macro mean Recall@1–50 among earlier dated development commits; ties use macro R@20, R@10, then simplicity",
        per_target_choices=choices, fixed_development_winners=frozen, feature_diagnostics=diagnostics,
        weight_diagnostics=weights, cpu_controls=paired_cpu,
        gpu_reference_matches_cpu_positive_ranks=(
            [sorted(r) for r in gpu_reference] == [sorted(r) for r in baseline])))
    with (args.input / "configurations.csv").open("w", newline="") as stream:
        fields = [*REFERENCE, "retained_fields", "dev_macro_mean_recall", "dev_recall20",
                  "dev_recall50", "exploratory_all_recall20", "exploratory_all_recall50"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for config, ranks in results:
            development, aggregate = metrics(ranks, dev), metrics(ranks, all_idx)
            writer.writerow({**config, "retained_fields": " ".join(names(config["mask"])),
                             "dev_macro_mean_recall": development["macro_mean_recall_1_to_50"],
                             "dev_recall20": development["recall"][20], "dev_recall50": development["recall"][50],
                             "exploratory_all_recall20": aggregate["recall"][20],
                             "exploratory_all_recall50": aggregate["recall"][50]})

    def format_metrics(m):
        return " | ".join([*(f"{m['recall'][k]:.1%}" for k in CUTOFFS),
                           f"{m['macro_mean_recall_1_to_50']:.1%}"])

    lines = [
        f"# {label} 의미 특성 제거와 XGBoost 조정", "",
        f"50커밋 · 후보 4,007개 · 확인 양성 76개 · {len(results):,}개 설정 · 새 모델 호출 0회", "",
        "순위 모델은 각 대상과 같은 프로젝트에서 날짜가 더 이른 커밋만 학습했다. "
        "조정 방식도 대상보다 앞선 개발 커밋에서만 골랐다. "
        "최신 12커밋은 프로젝트별 마지막 4커밋이며, 이전 실험에서도 관측된 코호트다. "
        "Recall@K는 양성 전체를 합산하며, 커밋 평균은 확인 양성이 있는 커밋에 같은 가중치를 준다.", "",
        "## 누적 50커밋", "",
        "| 방식 | R@5 | R@10 | R@20 | R@50 | 커밋 평균 Recall@1–50 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "change_line_distance": "변경 줄 거리",
        "published_static_xgb": "기존 정적 XGBoost",
        direct_key: f"{label} 직접 순위",
        reference_key: f"기존 {label} + XGBoost",
        "gpu_reference": f"기존 {label} + XGBoost의 {backend.upper()} 대조군",
        "tuned_all": "모든 조건에서 과거 데이터로 조정",
        "tuned_existing_static_only": "기존 정적 특성만 조정",
        "tuned_mudelta_static_only": "MuDelta 정적 특성 일부만 조정",
        "tuned_combined_static_only": "두 정적 특성 집합을 결합해 조정",
        "tuned_existing_plus_semantics": "기존 정적 + 의미 특성 조정",
        "tuned_combined_plus_semantics": "두 정적 집합 + 의미 특성 조정",
    }
    for key, label in labels.items():
        lines.append(f"| {label} | {format_metrics(scores[key]['all'])} |")
    lines.extend(["", "## 최근 12커밋", "",
                  "| 방식 | R@5 | R@10 | R@20 | R@50 | 커밋 평균 Recall@1–50 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for key, label in labels.items():
        lines.append(f"| {label} | {format_metrics(scores[key]['latest'])} |")
    if paired_cpu:
        lines.extend(["", "## CPU 대조군", "",
                      "기존 공개 결과와 같은 CPU 구현에서 depth 6, 트리 상한 100, patience 50, "
                      "weight 1로 확인했다.", "",
                      "| 특성 | 의미 특성 | R@5 | R@10 | R@20 | R@50 | 커밋 평균 Recall@1–50 |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for _, record in sorted(paired_cpu.items()):
            config = record["config"]
            if config["min_child_weight"] == 1 and config["mask"] in (0, ALL):
                semantics = "없음" if config["mask"] == 0 else "7개"
                lines.append(f"| {config['static']} | {semantics} | {format_metrics(record['metrics']['all'])} |")
    lines.extend(["", "## 고정 설정 후보", "",
                  "개발 커밋을 묶어 고른 후보이며, 위 표의 커밋별 시간순 조정과 별개다.", ""])
    for key in ("tuned_all", "tuned_existing_plus_semantics", "tuned_combined_plus_semantics"):
        winner = frozen[key]
        lines.append(f"- {labels[key]} · {describe(winner['config'])}.")
    lines.extend(["", "## 의미 특성 하나씩 제거", "",
                  "기존 정적 특성, 깊이 6, 트리 상한 100, patience 50, weight 1 조건에서 비교했다.", "",
                  "| 제거한 특성 | 전체 R@20 | 전체 R@50 | 커밋 평균 Recall@1–50 |",
                  "|---|---:|---:|---:|"])
    for feature_label, mask in [("없음", ALL), *((name, ALL ^ (1 << bit)) for bit,name in enumerate(FIELDS))]:
        m = diagnostics[f"compact:{mask}"]["metrics"]["all"]
        lines.append(f"| {feature_label} | {m['recall'][20]:.1%} | {m['recall'][50]:.1%} | {m['macro_mean_recall_1_to_50']:.1%} |")
    lines.extend(["", "## \x60min_child_weight\x60 민감도", "",
                  "기존 정적 특성과 의미 특성 7개를 고정했다.", "",
                  "| Weight | 전체 R@10 | R@20 | R@50 | 커밋 평균 Recall@1–50 |",
                  "|---|---:|---:|---:|---:|"])
    for weight, result in weights.items():
        m = result["all"]
        lines.append(f"| {weight} | {m['recall'][10]:.1%} | {m['recall'][20]:.1%} | "
                     f"{m['recall'][50]:.1%} | {m['macro_mean_recall_1_to_50']:.1%} |")
    lines.extend(["", "## 특성과 비용", "",
                  "- MuDelta의 정적 특성 중 현재 후보에 맞춰 계산한 범위는 변이 연산자, AST 부모와 자식, "
                  "같은 문장·식의 후보 수, diff hunk, 변이 문장과 조건문 변경 여부다. CFG, 의존성 그래프, "
                  "GumTree 특성은 이 실험 범위 밖이다.",
                  f"- 의미 특성 하나를 학습에서 제거해도 {label}의 같은 응답에서 나머지 변이 특성을 얻는다. "
                  "변이 의미 특성을 전부 빼는 설정부터 변이별 호출을 없앨 수 있다.",
                  f"- {backend.upper()} 워커 {args.shards}개의 분할 실행 시간은 "
                  f"{min(t['seconds'] for t in timings)/60:.1f}–{max(t['seconds'] for t in timings)/60:.1f}분이다.",
                  "", "[설정·곡선·프로젝트별 결과](results.json)", ""])
    (args.output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(args.output / "README.md")


if __name__ == "__main__":
    main()
