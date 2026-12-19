"""Ablate cached model semantics and tune chronological XGBoost on the frozen 50 commits."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import time

import numpy as np
import xgboost as xgb

from cohort_data import CACHE, PROJECTS, REPORT, WORK, cli_repository, read, save
from cohort import OPS, edits, git, parser_for, walk
from display_names import SOL_LOW
from evaluate import fit_predict, static_features
from extract import BATCH, unpack
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES
from run_full_cohort import chronological
from run_qwen_xgb_comparison import population

ROOT = CACHE / "qwen8b-ablation"
REPO = CACHE.parents[2]
CLI = CACHE / "commons-cli-expansion"
FIELDS = COMMIT_FEATURES | MUTANT_FEATURES
ALL = (1 << len(FIELDS)) - 1
COMMIT = (1 << len(COMMIT_FEATURES)) - 1
ANCHORS = sorted({0, COMMIT, ALL ^ COMMIT, ALL, *(1 << i for i in range(len(FIELDS))),
                  *(ALL ^ (1 << i) for i in range(len(FIELDS)))})
WEIGHTS = (0, .05, .1, .25, .5, 1, 2, 5, 10, 20)
CUTOFFS = (5, 10, 20, 50)
STATIC = ("compact", "mudelta_subset", "combined")
MODELS = {
    "qwen8": ("Qwen3-8B", "qwen_xgb", "qwen8"),
    "sol": (SOL_LOW, "sol_xgb", "sol"),
}
CONDITIONAL = {"if_statement", "while_statement", "for_statement", "do_statement",
               "switch_statement", "switch_expression", "conditional_expression", "ternary_expression"}
STATIC_COLUMNS = (
    "Complexity", "NumTieDeps", "AstNumParents", "AstChildHasIdentifier",
    "AstChildHasLiteral", "AstChildHasOperator", "NumHunks", "MutantOnModification",
    "NumConditional", "ChangesCondition",
    *(f"TypeAstParent_bit_{i}" for i in range(16)),
    *(f"TypeMutant_{op}" for op in sorted(OPS)),
)


def candidate_static(case, plan):
    """Extract the source-level subset of MuDelta Fig. 3 and 4 using C/Java syntax."""
    repo = (CACHE / case["project"] / "source.git" if case["project"] in PROJECTS
            else cli_repository())
    parser = parser_for(plan["language"])
    root = case.get("java_source", "src" if case["project"] == PROJECTS[0] else "src/main/java")
    change = git(repo, "diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                 "--unified=3", plan["pre"], plan["post"], "--", root)
    hunks = sum(line.startswith(b"@@ ") for line in change.splitlines())
    changed = {}
    path = None
    for line in change.splitlines():
        if line.startswith(b"+++ "):
            path = line[6:].decode() if line.startswith(b"+++ b/") else None
        elif line.startswith(b"@@ "):
            bounds = line.split()[2][1:].split(b",")
            next_line = int(bounds[0]) - 1
        elif path and line.startswith(b"+"):
            changed.setdefault(path, set()).add(next_line)
            next_line += 1
        elif path and line.startswith(b" "):
            next_line += 1

    @lru_cache(maxsize=None)
    def blob(path):
        return git(repo, "show", f"{plan['post']}:{path}")

    altered_conditions = 0
    edits_to_condition = False
    for path, lines in changed.items():
        if not path.endswith(".c" if plan["language"] == "C" else ".java"):
            continue
        for node in walk(parser.parse(blob(path)).root_node):
            if node.type not in CONDITIONAL:
                continue
            first, last = node.start_point.row, node.end_point.row
            if any(first <= line <= last for line in lines):
                altered_conditions += 1
            condition = node.child_by_field_name("condition")
            if condition and any(condition.start_point.row <= line <= condition.end_point.row for line in lines):
                edits_to_condition = True

    nodes = {}
    counts = Counter()
    expr_counts = Counter()
    for row in plan["candidates"]:
        path = row["file"]
        if path not in nodes:
            nodes[path] = edits(parser, blob(path))
        _, op, offset, expr, _ = nodes[path][row["line"] - 1, row["column"]]
        if (op, offset) != (row["original"], row["after_byte"]):
            raise ValueError(f"Candidate site changed: {row['id']}")
        statement = expr
        while statement.parent and not (statement.type.endswith("_statement") or
                                        statement.type in ("declaration", "local_variable_declaration")):
            statement = statement.parent
        counts[path, statement.start_byte] += 1
        expr_counts[path, expr.start_byte, expr.end_byte] += 1
        nodes[row["id"]] = expr, statement
    matrix = []
    for row in plan["candidates"]:
        expr, statement = nodes[row["id"]]
        depth, parent = 0, expr.parent
        while parent:
            depth += 1
            parent = parent.parent
        children = expr.named_children
        path = row["file"]
        type_code = expr.parent.grammar_id if expr.parent else 0
        if type_code >= 2 ** 16:
            raise ValueError("AST grammar type exceeds fixed encoding")
        matrix.append([
            counts[path, statement.start_byte], expr_counts[path, expr.start_byte, expr.end_byte], depth,
            any(n.type in ("identifier", "field_identifier") for n in children),
            any("literal" in n.type or n.type in ("true", "false", "null") for n in children),
            any(n.child_by_field_name("operator") is not None for n in children),
            hunks, any(statement.start_point.row <= line <= statement.end_point.row for line in changed.get(path, ())),
            altered_conditions, edits_to_condition,
            *((type_code >> bit) & 1 for bit in range(16)),
            *(row["original"] == op for op in sorted(OPS)),
        ])
    return np.asarray(matrix, dtype=np.float32)


def sol_matrices(cases):
    from run_cli_all_methods import gather
    from score_sol_sweep import load

    original = [case for case in cases if "java_source" not in case]
    cli = [case for case in cases if "java_source" in case]
    old_data, old_matrix, _ = load(original, ["24"])
    new_data, new_matrix, _ = gather(cli)
    return old_data | new_data, old_matrix["full", "24"] | new_matrix["sol_xgb"]


def assemble(model="qwen8"):
    cases = population()
    sol_data, sol_matrix = sol_matrices(cases) if model == "sol" else ({}, {})
    frozen = read(REPORT / "summary.json")["inputs"]
    old = next(p.parent for p in WORK.glob("*/protocol.json") if read(p)["identity"] == frozen)
    data, compact, mudelta, semantic = {}, {}, {}, {}
    for case in cases:
        uid, folder = case["post"], Path(case["path"])
        plan = read(folder / "plan.json")
        rows = plan["candidates"]
        ids = [row["id"] for row in rows]
        if "java_source" in case:
            work = CLI / "qwen-semantic6"
            truth = {k: v["relevant"] for k, v in read(folder / "labels.json").items()}
        else:
            work = old
            truth = read(folder / "evaluation.json")
        if len(ids) != len(set(ids)) or set(ids) != set(truth):
            raise ValueError(f"Candidate population differs for {uid}")
        compact[uid] = np.asarray([static_features(row) for row in rows], dtype=np.float32)
        mudelta[uid] = candidate_static(case, plan)
        if model == "sol":
            if sol_data[uid]["ids"].tolist() != ids:
                raise ValueError(f"Cached GPT-6.2 Sol (Low) candidate order differs for {uid}")
            width = compact[uid].shape[1]
            if not np.array_equal(sol_matrix[uid][:, :width], compact[uid]):
                raise ValueError(f"Cached static features differ for {uid}")
            splits = np.cumsum([len(choices) for choices in FIELDS.values()])
            columns = np.split(sol_matrix[uid][:, width:], splits[:-1], axis=1)
            if any(part.shape[1] != len(choices) or not (part.sum(axis=1) == 1).all()
                   for part, choices in zip(columns, FIELDS.values(), strict=True)):
                raise ValueError(f"Invalid GPT-6.2 Sol (Low) feature columns for {uid}")
        else:
            columns = qwen_columns(work, old, uid, ids)
        semantic[uid] = columns
        data[uid] = dict(ids=np.asarray(ids), y=np.asarray([-1 if truth[i] is None
                                                           else int(truth[i]) for i in ids]),
                         distance=compact[uid][:, 0], case=case)
    if sum((row["y"] == 1).sum() for row in data.values()) != 76:
        raise ValueError("Expected 76 confirmed positives")
    return cases, data, compact, mudelta, semantic


def qwen_columns(work, old, uid, ids):
    intent = read(work / "intents" / f"{uid}.json")["result"]
    responses = []
    for lo in range(0, len(ids), BATCH):
        if work == old:
            part = unpack(work / "batches" / f"{uid}-{lo:04}-06-0.json.gz")
        else:
            part = read(work / "batches" / f"{uid}-{lo:04}.json")
        decisions = part["settings"]["0"]["decisions"]
        if part["ids"] != ids[lo:lo + BATCH] or len(decisions) != len(part["ids"]):
            raise ValueError(f"Cached Qwen outputs differ for {uid}:{lo}")
        responses.extend(decisions)
    columns = []
    for field, choices in FIELDS.items():
        values = ([intent[field]] * len(ids) if field in COMMIT_FEATURES
                  else [response[field] for response in responses])
        codes = [choices.index(value) for value in values]
        columns.append(np.eye(len(choices), dtype=np.float32)[codes])
    return columns


def feature_matrix(compact, mudelta, semantic, static, mask):
    features = {}
    for uid in compact:
        base = []
        if static in ("compact", "combined"):
            base.append(compact[uid])
        if static in ("mudelta_subset", "combined"):
            base.append(mudelta[uid])
        additions = [group for bit, group in enumerate(semantic[uid]) if mask & (1 << bit)]
        features[uid] = np.column_stack(base + additions)
    return features


def groups():
    """Fit a full categorical powerset at depth 6, then expand depth and tree budget on anchors."""
    full_grid = ((static, mask, weight, 6, ((100, 50),))
                 for static, mask, weight in product(STATIC, range(ALL + 1), WEIGHTS)
                 if not (mask in ANCHORS and weight in (0, .25, 1, 5, 20)))
    anchor_grid = ((static, mask, weight, depth, ((32, 10), (100, 25), (100, 50), (300, 50)))
                   for static, mask, weight, depth in
                   product(STATIC, ANCHORS, (0, .25, 1, 5, 20), (2, 4, 6, 10)))
    jobs = [*full_grid, *anchor_grid]
    return sorted(jobs, key=lambda job: (job[3] != 6, job[1] not in ANCHORS,
                                         job[2] != 1, job[0], job[1], job[2]))


def earlier_cases(cases):
    return {c["post"]: [p["post"] for p in cases if p["project"] == c["project"]
            and int(p["date"]) < int(c["date"])] for c in cases}


def evaluate_group(group, cases, data, matrices, eligible, device):
    static, mask, weight, depth, limits = group
    matrix = feature_matrix(*matrices, static, mask)
    ranks = {limit: [] for limit in limits}
    for case in cases:
        uid = case["post"]
        info = data[uid]
        if not np.any(info["y"] == 1):
            for result in ranks.values():
                result.append([])
            continue
        prior = eligible[uid]
        if prior:
            predictions = fit_predict(data, matrix, prior, [uid], depth, limits,
                                      min_child_weight=weight, device=device)
        else:
            predictions = {limit: (-info["distance"], 0, "distance") for limit in limits}
        for limit, (scores, _, _) in predictions.items():
            order = np.lexsort((info["ids"], info["distance"], -scores))
            ranks[limit].append((np.flatnonzero(info["y"][order] == 1) + 1).tolist())
    return [[make_config(static, mask, weight, depth, *limit), ranks[limit]] for limit in limits]


def make_config(static, mask, weight, depth, cap, patience):
    return dict(static=static, mask=mask, min_child_weight=weight, depth=depth, max_trees=cap, patience=patience)


def assert_published(cases, data, compact, mudelta, semantic, *, model="qwen8"):
    matrix = feature_matrix(compact, mudelta, semantic, "compact", ALL)
    rows = chronological(cases, data, {"all": matrix}, "all", projects=tuple(dict.fromkeys(c["project"] for c in cases)))
    label, method, _ = MODELS[model]
    published = read(REPO / "docs/final-evaluation/all-methods.json")["methods"][method]["combined"]["rows"]
    def ranks(records):
        return {row["post"]: sorted(row["positive_ranks"]) for row in records}
    if ranks(rows) != ranks(published):
        raise ValueError(f"Cached {label} baseline ranks differ from the published 50-commit run")
    return ranks(rows)


def run(shard, shards, device, output=ROOT, model="qwen8"):
    now = time.monotonic()
    cases, data, *matrices = assemble(model)
    baseline = assert_published(cases, data, *matrices, model=model)
    work = output / f"worker-{shard}"
    jobs = groups()[shard::shards]
    eligible = earlier_cases(cases)
    if [int(c["date"]) for c in cases if c["project"] == PROJECTS[0]] != sorted(
            int(c["date"]) for c in cases if c["project"] == PROJECTS[0]):
        raise ValueError("Unexpected frozen commit order")
    print(f"Baseline parity verified. {len(jobs)} fit groups on {device}.", flush=True)
    save(work / "protocol.json", dict(cases=cases, baseline=baseline, groups=jobs, device=device, model=model))
    for i, group in enumerate(jobs):
        output = work / f"{i:04}.json"
        if not output.exists():
            results = evaluate_group(group, cases, data, matrices, eligible, device)
            save(output, results)
        if i < 2 or (i + 1) % 50 == 0 or i + 1 == len(jobs):
            print(f"{i+1}/{len(jobs)} groups after {time.monotonic()-now:.1f}s", flush=True)
    save(work / "completed.json", dict(groups=len(jobs), seconds=time.monotonic()-now,
                                      device=device, xgboost=xgb.__version__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--model", choices=MODELS, default="qwen8")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        cases, data, *matrices = assemble(args.model)
        rows = assert_published(cases, data, *matrices, model=args.model)
        print(f"Published {MODELS[args.model][0]} baseline reproduced for {len(rows)} commits.")
    else:
        run(args.shard, args.shards, args.device, args.output, args.model)


if __name__ == "__main__":
    main()
