"""Reconstruct matched mutant-level packets and evaluate additional scheduling controls."""

import argparse
import importlib.util
import json
import math
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import study

# study sets up the historical experiment module paths.
# isort: split
import run_proposal_50 as proposal
from audit_filter_receipts import compact_observation, read_gzip, save_bundle
from blind_order import ordered_tests
from codex_blind import encode
from cohort_data import CACHE, read, save
from filter_reference import uniform_expected
from filtering import test_context
from run_lexical_filter import identifiers
from selection import history_vectors

HERE = Path(__file__).resolve().parent
WORK = CACHE / "matched-controls-20"
BUNDLE = HERE / "matched-controls.json.gz"
RESULTS = HERE / "matched-results.json"
# The historical sweep also provides an unrelated top-level evaluate module.
spec = importlib.util.spec_from_file_location(
    "fixed_pool_evaluate", HERE / "evaluate.py"
)
evaluate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = evaluate
spec.loader.exec_module(evaluate)
ARMS = ("sol_groups", "retrieval", "individual_overlap")


def inputs(case):
    folder = Path(case["path"])
    plan = read(folder / "plan.json")
    parent = read(folder / "initial/pre.json")
    tests = sorted(t for t, v in parent["original"].items() if v is not None)
    vectors = history_vectors(parent)
    ordered = sorted(
        plan["candidates"],
        key=lambda r: (-len(vectors[r["id"]]["killed"]), r["distance"], r["id"]),
    )
    selected = [r["id"] for r in ordered[:20]]
    repo = proposal.repo_for(case)
    groups = test_context(plan, repo, tests)
    jobs, mapping = proposal.filter_packets(
        proposal.candidate_cards(case, plan), groups, {}, selected, "code_only", []
    )
    return plan, tests, selected, groups, jobs, mapping


def prepare():
    all_jobs = []
    for case in study.cases():
        jobs = inputs(case)[4]
        for i, (packet, schema) in enumerate(jobs):
            all_jobs.append(
                {
                    "key": f"{case['post']}-{i}",
                    "system": proposal.FILTER,
                    "prompt": packet,
                    "schema": schema,
                }
            )
    WORK.mkdir(parents=True, exist_ok=True)
    source = WORK / "jobs.jsonl"
    queue = "".join(encode(j) + "\n" for j in all_jobs)
    if source.exists() and source.read_text() != queue:
        raise ValueError("Frozen prompt queue changed")
    source.write_text(queue)
    print(len(all_jobs), "blinded requests", flush=True)


def terms(text):
    """Split identifiers, options, words and literal numbers for C and Java tests."""
    text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return Counter(re.findall(r"[a-z]+|[0-9]+", text.lower()))


def retrieval(plan, repo, tests, selected):
    docs = {}
    for t in tests:
        desc = study.describe(plan, repo, t)
        docs[t] = terms(
            " ".join(" ".join(v) if isinstance(v, list) else v for v in desc.values())
        )
    df = Counter(word for doc in docs.values() for word in doc)
    lengths = {test: sum(doc.values()) for test, doc in docs.items()}
    avg = mean(lengths.values()) or 1
    by_file = {}
    for patch in plan["diffs"]:
        edits = " ".join(
            line[1:]
            for line in patch["diff"][:1200].splitlines()
            if line.startswith(("+", "-"))
        )
        query = terms(edits)
        weights = {
            w: 1000 * n / (n + 1000) * math.log((len(docs) + 1) / (df[w] + 0.5)) ** 2
            for w, n in query.items()
            if df[w]
        }
        scores = {}
        for test, doc in docs.items():
            norm = 0.7 + 0.3 * lengths[test] / avg
            scores[test] = math.fsum(
                weight * doc[w] / (doc[w] + norm) for w, weight in weights.items()
            )
        by_file[patch["file"]] = ordered_tests(tests, scores)[
            : math.ceil(len(tests) / 4)
        ]
    files = {r["id"]: r["file"] for r in plan["candidates"]}
    return {m: by_file[files[m]] for m in selected}


def individual_overlap(plan, repo, tests, selected):
    documents = {}
    for t in tests:
        desc = study.describe(plan, repo, t)
        documents[t] = identifiers(
            " ".join(" ".join(v) if isinstance(v, list) else v for v in desc.values())
        )
    by_file = {}
    for patch in plan["diffs"]:
        # A real newline separates diff lines. The historical implementation used a literal backslash-n.
        words = identifiers(
            "\n".join(
                s[1:]
                for s in patch["diff"][:1200].splitlines()
                if s.startswith(("+", "-"))
            )
        )
        scores = {t: len(words & doc) for t, doc in documents.items()}
        by_file[patch["file"]] = ordered_tests(tests, scores)[
            : math.ceil(len(tests) / 4)
        ]
    files = {r["id"]: r["file"] for r in plan["candidates"]}
    return {m: by_file[files[m]] for m in selected}


def grades():
    raw = [json.loads(line) for line in (WORK / "sol.jsonl").read_text().splitlines()]
    runtime = read_gzip(HERE / "model-grades.json.gz")["sol"]["runtime"]
    if any(r["runtime"] != runtime for r in raw):
        raise ValueError("Sol group and file graders used different runtimes")
    fields = (
        "signature",
        "answer",
        "input_tokens",
        "output_tokens",
        "seconds",
        "batch_started_unix",
        "batch_finished_unix",
    )
    sol = {r["key"]: {k: r[k] for k in fields} for r in raw}
    if len(sol) != len(raw):
        raise ValueError("Duplicate model judgment")
    return {"runtime": runtime, "sol": sol, "qwen": qwen_grades()}


def qwen_grades():
    # The Qwen group control is fixed. A fresh checkout reuses its shipped
    # answers, while the first export reads the original worker receipts.
    qwen = read_gzip(BUNDLE).get("qwen", {}) if BUNDLE.exists() else {}
    for c in study.cases():
        directory = (
            CACHE
            / "parent-kill-filter-50/qwen8"
            / c["project"]
            / "receipts"
            / c["post"]
            / "filter/code_only"
        )
        for f in directory.glob("*.json"):
            r = read(f)
            tag = f"{c['post']}-{int(f.stem)}"
            row = {k: r[k] for k in ("signature", "answer", "usage")}
            if tag in qwen and row != qwen[tag]:
                raise ValueError(
                    "Qwen worker receipt differs from the published baseline"
                )
            qwen[tag] = row
    return qwen


def schedules(evidence, cases=None):
    historical = read_gzip(study.FIXED / "filter-receipts.json.gz")
    result = {}
    keys = set()
    models = ("qwen", "sol") if "sol" in evidence else ("qwen",)
    if cases is None:
        cases = study.cases()
    for c in cases:
        plan, tests, selected, groups, jobs, mapping = inputs(c)
        uid = c["post"]
        if selected != historical[uid]["chosen"]:
            raise ValueError("Mutant identities or packet order changed")
        orders = {}
        for model in models:
            responses = []
            for i, (packet, schema) in enumerate(jobs):
                key = f"{uid}-{i}"
                row = evidence[model][key]
                signature_input = (
                    ["qwen8", proposal.FILTER, packet, schema]
                    if model == "qwen"
                    else [evidence["runtime"], proposal.FILTER, encode(packet), schema]
                )
                if study.digest(signature_input) != row["signature"]:
                    raise ValueError(f"Model input differs for {model} {key}")
                proposal.validate(schema, row["answer"])
                keys.add(key)
                responses.append(row)
            orders[model] = proposal.group_order(groups, selected, responses, mapping)
        if orders["qwen"] != historical[uid]["schedules"]["qwen8_code"]:
            raise ValueError("Qwen schedule differs from the published native control")
        result[uid] = {"sol_groups": orders["sol"]} if "sol" in orders else {}
        for arm, policy in (
            ("retrieval", retrieval),
            ("individual_overlap", individual_overlap),
        ):
            result[uid][arm] = policy(plan, proposal.repo_for(c), tests, selected)
        if any(
            set(s) != set(selected)
            or any(
                len(ts) != math.ceil(len(tests) / 4)
                or len(set(ts)) != len(ts)
                or not set(ts) <= set(tests)
                for ts in s.values()
            )
            for s in result[uid].values()
        ):
            raise ValueError("Mismatched candidates or test budget")
    if any(keys != set(evidence[m]) for m in models):
        raise ValueError("The group judgments do not cover exactly the frozen requests")
    return result


def freeze():
    evidence = grades()
    orders = schedules(evidence)
    target = WORK / "orders.json"
    if target.exists() and read(target) != orders:
        raise ValueError("Frozen schedules changed")
    save(target, orders)
    save_bundle(WORK / "grades.json.gz", evidence)
    print("Frozen", len(orders), "paired schedules before native execution", flush=True)


def freeze_text(arm):
    policy = {"retrieval": retrieval, "individual_overlap": individual_overlap}[arm]
    orders = {}
    for c in study.cases():
        plan, tests, selected, *_ = inputs(c)
        orders[c["post"]] = policy(plan, proposal.repo_for(c), tests, selected)
    target = WORK / (arm + ".json")
    if target.exists() and orders != read(target):
        raise ValueError("Frozen retrieval order changed")
    save(target, orders)


def native(workers, arm):
    if arm != "sol_groups":
        orders = read(WORK / (arm + ".json"))
    else:
        orders = {uid: row[arm] for uid, row in read(WORK / "orders.json").items()}
    os.environ.setdefault("JAVA_HOME", str(proposal.JDK))
    jobs = [(c, {arm: orders[c["post"]]}, str(WORK / arm)) for c in study.cases()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(evaluate.run_one, jobs))


def summarize(verify, text_only=False):
    if verify:
        bundle = read_gzip(BUNDLE)
    elif text_only:
        bundle = {"qwen": qwen_grades()}
    else:
        bundle = read_gzip(WORK / "grades.json.gz")
    orders = schedules(bundle)
    arms = ARMS if "sol" in bundle else ("retrieval", "individual_overlap")
    if not verify:
        for arm in ("retrieval", "individual_overlap"):
            if read(WORK / (arm + ".json")) != {u: s[arm] for u, s in orders.items()}:
                raise ValueError(
                    "Native text-control schedules differ from the frozen orders"
                )
        if "sol" in bundle and read(WORK / "orders.json") != orders:
            raise ValueError("Native schedules differ from reconstructed decisions")
        bundle["native"] = {}
    rows = []
    random_cases = []
    for c in study.cases():
        uid = c["post"]
        if not verify:
            runs = {a: read(WORK / a / (uid + ".json"))[a] for a in arms}
            bundle["native"][uid] = {
                a: {
                    "observations": compact_observation(r),
                    "sha256": study.digest(r["tests"]),
                    "seconds": r["wall_seconds"],
                    "errors": {
                        m: v["error"] for m, v in r["mutants"].items() if "error" in v
                    },
                }
                for a, r in runs.items()
            }
        _, parent, pre, post, labels = proposal.references(c)
        eligible_tests = {t for t, v in parent["original"].items() if v is not None}
        selection = orders[uid][arms[0]]
        random_cases.append(uniform_expected(labels, eligible_tests, selection))
        scores = {}
        for arm, order in orders[uid].items():
            ev = bundle["native"][uid][arm]
            if study.digest(order) != ev["sha256"] or ev["errors"]:
                raise ValueError(f"Schedule mismatch or execution error: {uid} {arm}")
            scores[arm] = evaluate.score_case(pre, post, order, ev["observations"])
            replay = evaluate.score_case(pre, post, order)
            if scores[arm] != replay:
                raise ValueError(
                    f"Native outcomes differ from reference at {uid} {arm}: {scores[arm]} vs {replay}"
                )
        rows.append(
            {"case": c["case"], "project": c["project"], "commit": uid, "arms": scores}
        )
    totals = evaluate.aggregate(rows)
    usage = {}
    models = ("qwen", "sol") if "sol" in bundle else ("qwen",)
    for model in models:
        rec = list(bundle[model].values())
        entries = [r.get("usage", r) for r in rec]
        usage[model] = {
            k: sum(v[k] for v in entries) for k in ("input_tokens", "output_tokens")
        }
        usage[model]["requests"] = len(rec)
        usage[model]["mutant_group_grades"] = sum(
            len(digits) for r in rec for digits in r["answer"].values()
        )
    if "sol" in usage:
        if (usage["sol"]["requests"], usage["sol"]["mutant_group_grades"]) != (
            usage["qwen"]["requests"],
            usage["qwen"]["mutant_group_grades"],
        ):
            raise ValueError("Group graders differ in the number of comparisons")
        usage["sol"]["wall_span_seconds"] = max(
            r["batch_finished_unix"] for r in bundle["sol"].values()
        ) - min(r["batch_started_unix"] for r in bundle["sol"].values())
    result = {
        "cases": rows,
        "native_all": totals,
        "usage": usage,
        "native_seconds": {
            a: sum(c[a]["seconds"] for c in bundle["native"].values()) for a in arms
        },
    }
    for arm, row in totals.items():
        if [
            row[k]
            for k in ("scheduled", "possible", "relevant_selected", "witness_pairs")
        ] != [14038, 55815, 28, 886]:
            raise ValueError("Study population differs")
        eligible = [c["arms"][arm] for c in rows if c["arms"][arm]["witness_pairs"]]
        row["mean_commit_recovery"] = mean(
            c["observed_witness_pairs"] / c["witness_pairs"] for c in eligible
        )
    positive = [
        e["witness_pairs_covered"] / c["arms"][arms[0]]["witness_pairs"]
        for e, c in zip(random_cases, rows, strict=True)
        if c["arms"][arms[0]]["witness_pairs"]
    ]
    result["uniform_expected"] = {
        key: math.fsum(r[key] for r in random_cases) for key in random_cases[0]
    }
    result["uniform_expected"]["mean_commit_recovery"] = mean(positive)
    if verify:
        if result != read(RESULTS):
            raise ValueError("Published comparison differs")
    else:
        save_bundle(BUNDLE, bundle)
        save(RESULTS, result)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "prepare",
            "freeze",
            "freeze-text",
            "native",
            "report",
            "report-text",
            "verify",
        ],
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if study.EXTENSION != "project-20":
        parser.error("The matched comparison requires the report cohort")
    if args.stage == "native":
        if not args.arm:
            parser.error("--arm is required for native")
        native(args.workers, args.arm)
    elif args.stage == "freeze-text":
        if args.arm not in ("retrieval", "individual_overlap"):
            parser.error("--arm must name one of the two text controls")
        freeze_text(args.arm)
    elif args.stage in {"report", "report-text", "verify"}:
        if (
            args.stage == "report-text"
            and BUNDLE.exists()
            and "sol" in read_gzip(BUNDLE)
        ):
            parser.error("The published bundle already contains the full comparison")
        summarize(args.stage == "verify", args.stage == "report-text")
    elif args.stage == "prepare":
        prepare()
    else:
        freeze()
