"""Replay the full-candidate, paired graph-context ranking study from its receipts."""

import argparse
import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from model_jobs import REPORT, WORK, baseline, original, parity_keys, reused, study, with_graph

# Import the original scorer after model_jobs has made its sibling modules available.
import history_prompt_report as metrics

STAGES = ("qwen-control", "qwen-graph", "sol-graph")
METHOD_NAMES = {
    "distance": "Changed-line distance",
    "parent_kills": "Parent kill count",
    "ensemble": "Static ensemble",
    "qwen_control": "Qwen3-8B · RIP + parent",
    "qwen_graph": "Qwen3-8B · RIP + parent + graph",
    "sol_control": "GPT-6.2 Sol (Low) · RIP + parent",
    "sol_graph": "GPT-6.2 Sol (Low) · RIP + parent + graph",
}


def audit_inputs():
    cases, controls, members = baseline()
    evidence = original.compressed(REPORT / "graph-evidence.json.gz")
    reg = study.read(REPORT / "model-registration.json")
    graph = with_graph(controls, members, evidence)
    checks = {
        "control_sha256": controls,
        "members_sha256": members,
        "graph_evidence_sha256": evidence,
        "graph_jobs_sha256": graph,
    }
    if (
        any(original.checksum(value) != reg[k] for k, value in checks.items())
        or hashlib.sha256((REPORT / "model-protocol.md").read_bytes()).hexdigest() != reg["protocol_sha256"]
    ):
        raise ValueError("Frozen graph experiment registration mismatch")
    old = reused(controls, members)
    creg = study.read(REPORT / "control-registration.json")
    if (
        creg["control_sha256"] != reg["control_sha256"]
        or creg["members_sha256"] != reg["members_sha256"]
        or sorted(parity_keys(old["qwen"])) != creg["qwen_batch_parity"]
    ):
        raise ValueError("Frozen control registration mismatch")
    old_qwen = old["qwen"]
    parity = parity_keys(old_qwen)
    expected_queue = [
        {k: v for k, v in job.items() if k != "pair_group"}
        for key, job in controls.items()
        if key not in old_qwen or key in parity
    ]
    if original.checksum(expected_queue) != creg["qwen_jobs_sha256"]:
        raise ValueError("Qwen fresh-control queue mismatch")
    manifest_path = study.ROOT / "datasets/cohort-50/manifest.json"
    manifest = study.read(manifest_path)
    with tarfile.open(manifest_path.parent / manifest["archive"]["path"]) as source:
        for case in manifest["cases"]:
            c = cases[case["post"]]
            with source.extractfile(case["path"] + "/plan.json") as stream:
                sites = json.load(stream)["candidates"]
            order = [r["id"] for r in sorted(sites, key=lambda r: (r["distance"], r["id"]))]
            blind = sorted(order, key=lambda i: hashlib.sha256(("hp-v1/" + i).encode()).digest())
            if (
                c["order"] != order
                or len(set(order)) != len(order)
                or blind != [i for g in c["groups"] for i in g]
            ):
                raise ValueError("Membership, tie breaking or blind presentation differs from frozen source")
    return cases, controls, members, graph, old


def read_diagnostics(stage, receipts):
    target = WORK / (stage + "-receipts.jsonl")
    prefix = hashlib.sha256(str(target.resolve()).encode()).hexdigest()[:24]
    discarded = []
    for source in sorted((WORK.parent / "history-prompt-sol" / prefix).glob("*.json")):
        record = study.read(source)
        if record.get("recovered_into_receipt"):
            raise ValueError("Unexpected out-of-band Sol recovery")
        finish = int(source.stem.rsplit("-", 1)[1]) / 1.0e9
        success = receipts[record["key"]]
        if success["batch_started_unix"] <= finish <= success["batch_finished_unix"]:
            attempt = success["attempts"][record["attempt"] - 1]
            if attempt["status"] != "error" or attempt["usage"] != record["usage"]:
                raise ValueError("Failed attempt differs from its retry receipt")
        else:
            discarded.append({k: record[k] for k in ("key", "attempt", "seconds", "usage")})
    return discarded


def archive():
    reduced, runtimes = {}, {}
    keep = (
        "key",
        "answer",
        "signature",
        "prompt_sha256",
        "seconds",
        "calls",
        "input_tokens",
        "output_tokens",
        "cached_input_tokens",
        "batch_id",
        "batch_size",
        "batch_seconds",
        "batch_started_unix",
        "batch_finished_unix",
        "cuda_visible_devices",
        "worker_pid",
        "worker_started_unix",
        "model_ready_unix",
        "finish_reason",
        "attempts",
        "usage",
    )
    for stage in STAGES:
        rows = []
        for line in (WORK / (stage + "-receipts.jsonl")).read_text().splitlines():
            raw = json.loads(line)
            runtime = raw["runtime"]
            rid = original.checksum(runtime)
            runtimes[rid] = runtime
            row = {k: raw[k] for k in keep if k in raw}
            row["runtime_id"] = rid
            if stage == "sol-graph":
                row["session_sha256"] = hashlib.sha256(raw["thread_id"].encode()).hexdigest()
            rows.append(row)
        keyed = {r["key"]: r for r in rows}
        if len(keyed) != len(rows):
            raise ValueError("Duplicated fresh receipt")
        failures = read_diagnostics(stage, keyed) if stage == "sol-graph" else []
        reduced[stage] = dict(rows=sorted(rows, key=lambda r: r["key"]), discarded=failures)
    return dict(runtimes=runtimes, stages=reduced)


def records(inputs, archived):
    _, controls, members, graph, old = inputs
    old_qwen = old["qwen"]
    methods = {
        "sol_control": dict(old["sol"]),
        "qwen_control": dict(old_qwen),
        "sol_graph": {},
        "qwen_graph": {},
    }
    parity = parity_keys(old_qwen)
    graph_members = {k.replace("/rip_parent", "/rip_parent_graph"): v for k, v in members.items()}
    methods_members = {"graph": graph_members, "control": members}
    if set(archived["runtimes"]) != {r["runtime_id"] for model in old.values() for r in model.values()}:
        raise ValueError("Runtime drift relative to published controls")
    for stage in STAGES:
        model, arm = stage.split("-")
        fresh = archived["stages"][stage]["rows"]
        jobs = graph if arm == "graph" else controls
        needed = jobs.keys() if arm == "graph" else (jobs.keys() - old_qwen.keys()) | parity
        if {r["key"] for r in fresh} != needed or len(fresh) != len(needed):
            raise ValueError("Incomplete or duplicated fresh judgments")
        if stage == "sol-graph" and len({r["session_sha256"] for r in fresh}) != len(fresh):
            raise ValueError("Sol session reused across packets")
        for r in fresh:
            key = r["key"]
            runtime = archived["runtimes"][r["runtime_id"]]
            if (
                r["runtime_id"] != next(iter(old[model].values()))["runtime_id"]
                or original.checksum(runtime) != r["runtime_id"]
            ):
                raise ValueError("Wrong model runtime")
            job = jobs[key]
            original.validate(r, job, methods_members[arm][key], runtime)
            if model == "sol" and (
                r["prompt_sha256"]
                != hashlib.sha256((job["system"] + "\n" + job["prompt"]).encode()).hexdigest()
                or r["calls"] != len(r["attempts"])
            ):
                raise ValueError("Sol transmitted prompt or attempt count mismatch")
            if arm == "control" and key in parity:
                if (
                    r["answer"] != old_qwen[key]["answer"]
                    or r["input_tokens"] != old_qwen[key]["input_tokens"]
                ):
                    raise ValueError(f"Qwen batching parity failed on {key}")
                continue
            methods[model + "_" + arm][key] = dict(r, source=stage)
    fresh_qwen = methods["qwen_graph"]
    reg = study.read(REPORT / "model-registration.json")
    if (
        sum(r["input_tokens"] for r in fresh_qwen.values()) != reg["total_qwen_input"]
        or original.checksum({k: r["input_tokens"] for k, r in fresh_qwen.items()})
        != reg["qwen_input_lengths_sha256"]
    ):
        raise ValueError("Delivered Qwen inputs differ from preflight")
    return methods, methods_members


def method_cost(rows, discarded):
    selected = [a for a in discarded if a["key"] in rows]
    failed_usage = [u for a in selected for u in (a["usage"] or [])]
    cost = metrics.costs(list(rows.values()))
    cost.update(
        discarded_requests=len(selected),
        discarded_unknown_usage=sum(not a["usage"] for a in selected),
        discarded_input_tokens=sum(u.get("input_tokens", 0) for u in failed_usage),
        discarded_output_tokens=sum(u.get("output_tokens", 0) for u in failed_usage),
        source_requests=dict(sorted(Counter(r["source"] for r in rows.values()).items())),
    )
    return cost


def fault_replay(orders, *, commits=None):
    sys.path.insert(0, str(study.ROOT / "datasets"))
    import score_fault_apfd as apfd

    summary = {}
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "ordering.json"
        for method, values in orders.items():
            path.write_text(
                study.pack({"cases": [dict(id=u, ranking=ranking) for u, ranking in values.items()]})
            )
            result = apfd.score(apfd.DATA, ["distance"], path, 100, 100, commits=commits)
            all_cases = result["all"]
            summary[method] = dict(
                reproduced_commits=all_cases["reproduced_commits"],
                registered_commits=result["registered_commits"],
                budget=100,
                repeats=100,
                reproduced=all_cases["methods"]["custom_xgboost"],
                registered_bounds=all_cases["registered_cohort_bounds"]["custom_xgboost"],
            )
    return summary


def evaluate(archived):
    inputs = audit_inputs()
    cases, _, _, _, old = inputs
    models, members = records(inputs, archived)
    old_history = original.compressed(study.REPORT / "graded-receipts.json.gz")["stages"]["final-sol"]
    old_sol = original.compressed(original.REPORT / "fresh-receipts.json.gz")
    if any(r["calls"] != 1 for r in old_sol["rows"]):
        raise ValueError("Review historical accounting before including embedded retries")
    dropped = {
        "sol_control": old_history["discarded_attempts"] + old_sol["failed_attempts"],
        "sol_graph": archived["stages"]["sol-graph"]["discarded"],
    }
    cost = {name: method_cost(rows, dropped.get(name, [])) for name, rows in models.items()}

    # Load target outcomes only after every expected model receipt has passed its input checks.
    truth = study.truth_ids()
    ensemble = metrics.ensemble_baseline(cases, truth)
    orderings = {m: {} for m in models}
    ranks = {}
    for uid, c in cases.items():
        ordered = {"distance": c["order"], "parent_kills": study.parent_order(c)}
        for name, rows in models.items():
            groups = members[name.split("_")[1]]
            grade = {}
            for key, row in rows.items():
                if key.split("/")[0] == uid:
                    grade.update(zip(groups[key], map(int, row["answer"]["grades"]), strict=True))
            if set(grade) != set(c["order"]):
                raise ValueError("Incomplete grades before joining target labels")
            orderings[name][uid] = ordered[name] = sorted(c["order"], key=lambda i: -grade[i])
        pos = {m: [k for k, i in enumerate(v, 1) if i in truth[uid]] for m, v in ordered.items()}
        pos["ensemble"] = ensemble[uid]
        by_method = {name: metrics.case_scores(row, len(c["order"])) for name, row in pos.items()}
        ranks[uid] = dict(project=c["project"], case=c["case"], size=len(c["order"]), methods=by_method)
    previous = study.read(original.REPORT / "results.json")["per_commit"]
    if any(ranks[u]["methods"]["sol_control"] != previous[u]["arms"]["rip_parent"] for u in cases):
        raise ValueError("Positive ranks differ from independent prior Sol control evaluation")
    used = {key.split("/")[0] for key in old["qwen"]}
    subsets = {
        "all": list(cases),
        "outside_original_24": [u for u in cases if u not in used],
        "without_coreutils_12": [
            u for u, c in cases.items() if (c["project"], c["case"]) != ("coreutils-18", "12")
        ],
    }
    for project in sorted({c["project"] for c in cases.values()}):
        subsets[project] = [u for u, c in cases.items() if c["project"] == project]
    if len(subsets["outside_original_24"]) != 26 or len(subsets["without_coreutils_12"]) != 49:
        raise ValueError("Registered sensitivity subset differs")
    totals = {}
    for scope, ids in subsets.items():
        result = {}
        for method in METHOD_NAMES:
            stats = {uid: ranks[uid]["methods"][method] for uid in ids}
            ag = metrics.aggregate(list(stats.values()))
            hit50 = sum(sum(p <= 50 for p in v["positive_ranks"]) for v in stats.values())
            ag["hits"]["50"] = hit50
            ag["recall"]["50"] = hit50 / ag["positives"] if ag["positives"] else None
            if method.endswith("_graph"):
                control = {uid: ranks[uid]["methods"][method.replace("_graph", "_control")] for uid in ids}
                ag["vs_control"] = metrics.paired(control, stats)
            result[method] = ag
        totals[scope] = result
    timing = {stage: metrics.timer(data["rows"]) for stage, data in archived["stages"].items()}
    check_cost = dict(
        metrics.costs([r for r in archived["stages"]["qwen-control"]["rows"] if r["key"] in old["qwen"]])
    )
    return dict(
        scopes=totals,
        per_commit=ranks,
        cost=cost,
        new_queue_timing=timing,
        qwen_parity_check_cost=check_cost,
        fault_apfd=fault_replay(orderings),
    )


def report(result):
    overall = result["scopes"]["all"]
    names = list(METHOD_NAMES)
    table = metrics.table
    size = overall["distance"]
    rows = []
    for m in names:
        stat = overall[m]
        row = [METHOD_NAMES[m], f"{stat['macro_aur20']:.1%}"]
        row += [
            f"{stat['hits'][k]}/{stat['positives']} ({stat['recall'][k]:.1%})"
            for k in ("5", "10", "20", "50")
        ]
        rows.append(row)
    parts = [
        "# Compiler paths in training-free mutant ranking",
        f"Both models ranked the same 4,007 mutants on {size['commits']} commits. "
        f"The {size['positives']} confirmed relevant mutants occur in {size['positive_commits']} commits. "
        "Each model received 358 blinded packets per condition.",
        "## Ranking at a fixed review budget",
        table(["Method", "Mean Recall@1–20", "Recall@5", "Recall@10", "Recall@20", "Recall@50"], rows),
        "The mean gives equal weight to each positive-bearing commit. The four budget columns pool individual relevant mutants. "
        "The archive retains all 50 commits. The statistical unit of the model comparison is a commit.",
        "## Where the graph changed early recall",
    ]
    contrasts = []
    for scope, methods in result["scopes"].items():
        row = [scope, methods["distance"]["commits"], methods["distance"]["positives"]]
        for model in ("qwen", "sol"):
            graph = methods[model + "_graph"]
            wins = graph["vs_control"]
            delta = 100 * (graph["macro_aur20"] - methods[model + "_control"]["macro_aur20"])
            row += [f"{delta:+.1f} pp", f"{wins['win']}/{wins['tie']}/{wins['loss']}"]
        contrasts.append(row)
    # Cli-38 was discussed before graph construction. Its influence on this result is a post hoc check.
    (example,) = [c for c in result["per_commit"].values() if c["case"] == "Cli-38"]
    others = [
        c["methods"]
        for c in result["per_commit"].values()
        if c["case"] != "Cli-38" and c["methods"]["distance"]["positives"]
    ]
    example_rows = []
    for model, label in (("qwen", "Qwen3-8B"), ("sol", "GPT-6.2 Sol (Low)")):
        control, graph = (model + "_" + arm for arm in ("control", "graph"))
        (before,) = example["methods"][control]["positive_ranks"]
        (after,) = example["methods"][graph]["positive_ranks"]
        delta = mean(m[graph]["aur"] - m[control]["aur"] for m in others)
        example_rows.append(
            f"{label} moved its one confirmed mutant from rank {before} to {after}. "
            f"Excluding Cli-38 changes the graph-minus-control difference to {100 * delta:+.2f} points."
        )
    parts += [
        table(
            [
                "Scope",
                "Commits",
                "Confirmed",
                "Qwen3-8B Δ",
                "Win/tie/loss",
                "GPT-6.2 Sol (Low) Δ",
                "Win/tie/loss",
            ],
            contrasts,
        ),
        "The 26-commit subset excludes both the original 12-commit prompt development set and its 12-commit final set. "
        "All 50 commits have appeared in earlier project evaluations. The Coreutils case 12 exclusion tests concentration.",
        "In a post hoc check we examined the previously discussed Cli-38 case. " + " ".join(example_rows),
        "## Inference cost",
    ]
    costs = []
    for method, c in result["cost"].items():
        costs.append(
            [
                METHOD_NAMES[method],
                c["requests"],
                f"{c['input_tokens']:,}",
                f"{c['cached_input_tokens']:,}",
                f"{c['output_tokens']:,}",
                f"{c['seconds']:,.1f}",
                c["calls"] - c["requests"] + c["discarded_requests"],
                f"{c['reported_failed_input_tokens'] + c['discarded_input_tokens']:,}",
                f"{c['reported_failed_output_tokens'] + c['discarded_output_tokens']:,}",
                c["failed_attempts_unknown_usage"] + c["discarded_unknown_usage"],
            ]
        )
    parts += [
        table(
            [
                "Method",
                "Retained",
                "Input",
                "Cached input",
                "Output",
                "Allocated seconds",
                "Failed attempts",
                "Extra input",
                "Extra output",
                "Unknown usage",
            ],
            costs,
        ),
        "Retained token counts come from each model's runtime. Cached input is a subset of input. "
        "Qwen time allocates batch seconds equally across its prompts. Sol time sums sessions and any in-session retries. "
        "Extra token counts cover reported usage for failed attempts. The released data distinguish retries from discarded sessions.",
        table(
            ["New queue", "Packets", "Request span (s)", "Cold-inclusive span (s)"],
            [
                [stage, len_stage, f"{r['request_span_seconds']:.1f}", f"{r['wall_with_cold_seconds']:.1f}"]
                for stage, len_stage in (("qwen-control", 160), ("qwen-graph", 358), ("sol-graph", 358))
                for r in [result["new_queue_timing"][stage]]
            ],
        ),
        "Qwen cold-inclusive time starts before loading the engine. Sol timing starts at the first session attempt. "
        "Both spans end at the last usable response and exclude teardown and scoring. "
        "The fresh Qwen control queue includes 152 previously unmeasured judgments and eight repeatability checks. "
        "All eight control repeats reproduced the archived grades and input token counts. "
        "The table of model costs uses the original responses for those eight packets. "
        "Earlier shared runs contributed 206 Qwen controls and all 358 Sol controls.",
        "## Observed fault revelation at budget 100",
    ]
    apfd_rows = []
    for method, data in result["fault_apfd"].items():

        def interval(x):
            lo, hi = x
            return f"{lo:.1%}" if lo == hi else f"{lo:.1%}–{hi:.1%}"

        obs = data["reproduced"]
        bounds = data["registered_bounds"]
        apfd_rows.append(
            [
                METHOD_NAMES[method],
                f"{data['reproduced_commits']}/{data['registered_commits']}",
                interval(obs["median_apfd"]),
                interval(obs["detection_rate_at_budget"]),
                interval(bounds["median_apfd"]),
            ]
        )
    parts += [
        table(
            [
                "Method",
                "Reproduced commits",
                "Median APFD on reproduced commits",
                "Fault detection at 100",
                "Median APFD bounds on all 50",
            ],
            apfd_rows,
        ),
        "This secondary endpoint replays the frozen fault-trigger evidence with the same 100 random seeds and test-selection "
        "rule as the original evaluation. Bounds include unresolved trigger outcomes. The all-50 interval also allows "
        "either first-step detection or no detection in commits whose original fault trigger could not be qualified.",
        "## Reproduction",
        "The archived replay checks prompt and runtime signatures, candidate membership, complete receipt coverage, "
        "Qwen token counts and the original Sol positive ranks. From the repository root run",
        "```bash\npython3 -B src/ours/graph_context/model_results.py --verify\n```",
        "To repeat inference in a fresh checkout, prepare the baseline and graph queues, run the model workers, then score their receipts. "
        "The graph preparation uses the model environment to verify the templated token counts. GPU indices 0 and 1 are used for Qwen. "
        "The Sol worker needs an authenticated Codex CLI session.",
        "```bash\npython3 -B src/ours/graph_context/model_jobs.py control\n"
        ".local/datasets/mutation-selection/model-env/bin/python -B src/ours/graph_context/model_jobs.py graph\n"
        "python3 -B src/ours/graph_context/model_run.py qwen-control\n"
        "python3 -B src/ours/graph_context/model_run.py qwen-graph\n"
        "python3 -B src/ours/graph_context/model_run.py sol-graph --workers 14\n"
        "python3 -B src/ours/graph_context/model_results.py --score-local\n```",
        "A new run writes its independent results under the local graph-50 work directory. "
        "The versioned registration and published receipts remain the reference for replay.",
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--score-local", action="store_true")
    args = parser.parse_args()
    archived = original.compressed(REPORT / "model-receipts.json.gz") if args.verify else archive()
    result = evaluate(archived)
    text = report(result)
    if args.verify:
        if (
            result != study.read(REPORT / "model-results.json")
            or text != (REPORT / "model-results.md").read_text()
        ):
            raise ValueError("Completed replay differs from saved findings")
    else:
        dest = WORK if args.score_local else REPORT
        study.store(dest / "model-receipts.json.gz", archived)
        study.store(dest / "model-results.json", result)
        study.atomic_bytes(dest / "model-results.md", text.encode())
    print(
        "Verified 50 commits, 4,007 full-pool candidates and complete receipts for both model pairs.",
        flush=True,
    )


if __name__ == "__main__":
    main()
