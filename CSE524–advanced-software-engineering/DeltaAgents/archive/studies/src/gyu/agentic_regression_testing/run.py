"""Run and compare raw, ReMT and AI-ReMT on the Commons IO pilot."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
import json
import sys
import time

from dataset.commons_io import Deadline, JUNIT, SCENARIOS, fetch, find_jdk, prepare, revision_ids, set_diff
from pipeline.decision_student import DecisionStudent
from pipeline.engine import apply_feedback, evaluate, reflection_cases, run_revision
from pipeline.history import History
from pipeline.local_model import QwenLocal, QWEN_MODEL
from pipeline.policy import MUTANTS_PER_BATCH
from pipeline.reasoning import Reasoning, api_quote, api_rates, read_env
from pipeline.run_log import RunLog


ROOT = Path(__file__).resolve().parent
METHODS = ("raw", "remt", "ai")


def options():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", *(scenario.name for scenario in SCENARIOS)], default="all")
    mutants = parser.add_mutually_exclusive_group()
    mutants.add_argument("--mutants", type=int, choices=(100, 200, 500), default=200,
                         help="Total mutant variants across both classes, split evenly")
    mutants.add_argument("--mutants-per-commit", type=int, choices=(50, 100, 250, 500),
                         help="Number of mutant variants at each selected commit")
    parser.add_argument("--commits", type=int, choices=(4, 10), default=4,
                        help="Total Commons IO snapshots, split into two lineages")
    parser.add_argument("--revision-set", choices=("original", "followup"), default="original",
                        help="Select the original snapshots or the disjoint ten-commit follow-up")
    parser.add_argument("--full", action="store_true", help="Process every pair instead of stopping at a confirmed kill")
    parser.add_argument("--no-prioritization", action="store_true",
                        help="Keep the dataset test order in partial mode")
    parser.add_argument("--jdk", help="JDK home when JAVA_HOME is unavailable")
    parser.add_argument("--model", default="gpt-6.1-terra")
    parser.add_argument("--decision-student", type=Path, help="Use the trained DistilBERT checkpoint for AI-ReMT decisions")
    parser.add_argument("--student-base", help="Local pretrained DistilBERT snapshot")
    parser.add_argument("--student-python", help="Python executable with PyTorch and Transformers")
    parser.add_argument("--student-wsl-distro", help="WSL distribution for the student Python executable")
    parser.add_argument("--llama-server", help="Local llama-server executable for --model qwen3-8b")
    parser.add_argument("--gguf", help="Local Qwen3 8B GGUF weights")
    parser.add_argument("--wsl-distro", help="WSL distribution for the llama-server binary")
    parser.add_argument("--llama-library-path", help="Linux directory with optional llama-server runtime libraries in WSL")
    parser.add_argument("--offline", action="store_true", help="Keep local RIP and omit API calls")
    parser.add_argument("--quote-api", action="store_true", help="Show maximum estimated API spend without calling the API")
    parser.add_argument("--api-approved-usd", metavar="DOLLARS", help="Enable API only within the explicitly approved estimate")
    parser.add_argument("--no-prediction", action="store_true")
    parser.add_argument("--no-reuse", action="store_true", help="Disable AI-ReMT reuse for an ablation")
    parser.add_argument("--prediction-threshold", "--prediction-estimate", type=float, default=0.2,
                        metavar="SECONDS", help="Route eligible pairs to prediction above this execution estimate")
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--audit-every", type=int, default=5)
    parser.add_argument("--reflect-every", type=int, default=4, metavar="EXECUTIONS")
    parser.add_argument("--reflection-batch", type=int, default=4)
    parser.add_argument("--max-prediction-calls", type=int, default=6)
    parser.add_argument("--max-reflection-calls", type=int, default=8)
    parser.add_argument("--max-policy-calls", type=int, help="Combined cap for Decision, Prioritization and Context")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--budget", type=float, default=175)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.revision_set == "followup" and args.commits != 10:
        parser.error("--revision-set followup requires --commits 10")
    args.mutants_per_commit = args.mutants_per_commit or args.mutants // len(SCENARIOS)
    if args.max_policy_calls is None:
        batches = (args.mutants_per_commit + MUTANTS_PER_BATCH - 1) // MUTANTS_PER_BATCH
        revisions = args.commits if args.scenario == "all" else args.commits // len(SCENARIOS)
        agents = int(not args.full and not args.no_prioritization) + int(args.decision_student is None)
        args.max_policy_calls = revisions * (agents * batches + 2)
    if not all(getattr(args, name) > 0 for name in
               ("workers", "audit_every", "reflect_every", "reflection_batch", "budget", "prediction_threshold")):
        parser.error("Timing, workers and batch options must be positive")
    if not 0 <= args.confidence <= 1 or min(args.max_prediction_calls, args.max_reflection_calls, args.max_policy_calls) < 0:
        parser.error("Invalid confidence or API call cap")
    if args.api_approved_usd is not None and (args.offline or args.quote_api):
        parser.error("--api-approved-usd requires a live run")
    if args.model == QWEN_MODEL and args.api_approved_usd is not None:
        parser.error("The local Qwen model has no paid API budget")
    if args.model != QWEN_MODEL and (args.llama_server or args.gguf or args.wsl_distro or args.llama_library_path):
        parser.error("Local runtime options require --model qwen3-8b")
    if not args.decision_student and (args.student_base or args.student_python or args.student_wsl_distro):
        parser.error("Student runtime options require --decision-student")
    return args


def max_api_calls(settings):
    return settings.max_prediction_calls + settings.max_reflection_calls + settings.max_policy_calls


def api_budget(settings, env):
    if settings.api_approved_usd is None and not settings.quote_api:
        return None, None
    rates = api_rates(env, settings.model)
    calls = max_api_calls(settings)
    quoted = api_quote(rates, calls).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    if not settings.quote_api:
        try:
            approved = Decimal(settings.api_approved_usd)
        except InvalidOperation:
            raise ValueError("--api-approved-usd must be a dollar amount") from None
        if not approved.is_finite() or approved < quoted:
            raise ValueError(f"Conservative quote is ${quoted} for up to {calls} calls. No API calls made.")
        if not env.get("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY is missing. No API calls made.")
    return rates, quoted


def report_file(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def submit_reflection(pool, llm, revision, rows, history, settings, report, strategy, log):
    start = time.monotonic()
    cases, reviewed = reflection_cases(revision, rows, history, settings.reflection_batch)
    report["reflection"] = {"samples": len(cases), "preparation_seconds": time.monotonic() - start}
    if cases:
        log.emit("agent", strategy=strategy, agent="reflection", source="llm_candidate" if llm.can_call else "observed_rip",
                 revision=revision.commit, cases=cases)
    if cases and llm.can_call:
        return pool.submit(reflect_job, llm, cases, strategy, revision.commit), reviewed, report
    return None


def reflect_job(llm, cases, strategy, revision):
    call_index = len(llm.calls)
    try:
        result = llm.reflect(cases, strategy, revision)
    except TimeoutError:
        result = {}
    return result, llm.stats(llm.calls[call_index:])


def collect_reflections(pending, *, wait=False):
    remaining = []
    for future, reviewed, report in pending:
        if not wait and not future.done():
            remaining.append((future, reviewed, report))
            continue
        feedback, stats = future.result()
        apply_feedback(reviewed, feedback)
        report["reflection"]["llm"] = stats
    return remaining


def summarize(scenarios, include_initial=False):
    first = 0 if include_initial else 1
    completed = [revision for case in scenarios for revision in case["revisions"][first:]
                 if "evaluation_seconds" in revision]
    warm = [revision["methods"] for revision in completed]
    shared_setup = sum(revision["dataset_preparation_seconds"] for revision in completed)
    totals = {}
    for name in METHODS:
        rows = [revision[name] for revision in warm]
        scores = [row["mutation_score"] for row in rows]
        mutants = sum(score["total"] for score in scores)
        killed = sum(score["killed"] for score in scores)
        unknown = sum(score["unknown"] for score in scores)
        totals[name] = {"seconds": sum(row["seconds"] for row in rows),
                        "executions": sum(row["executions"] for row in rows),
                        "execution_seconds_sum": sum(row["execution_seconds_sum"] for row in rows),
                        "mutants": mutants, "killed": killed, "unknown": unknown,
                        "kill_rate": killed / mutants if mutants and not unknown else None,
                        "kill_rate_lower": killed / mutants if mutants else None,
                        "kill_rate_upper": (killed + unknown) / mutants if mutants else None,
                        "reflection_seconds": sum(row.get("reflection", {}).get("preparation_seconds", 0)
                                                  + row.get("reflection", {}).get("llm", {}).get("seconds", 0)
                                                  for row in rows)}
        totals[name]["seconds_with_serial_reflection"] = totals[name]["seconds"] + totals[name]["reflection_seconds"]
        if name != "raw":
            totals[name]["seconds_with_shared_preparation"] = shared_setup + totals[name]["seconds"]
        if name == "ai":
            totals[name]["decision_seconds"] = sum(row["decision_seconds"] for row in rows)
    baseline, agent = totals["remt"], totals["ai"]
    for key in ("seconds", "seconds_with_serial_reflection", "seconds_with_shared_preparation"):
        totals["ai"][key + "_relative_to_remt"] = agent[key] / baseline[key] if baseline[key] else None
    return totals


def print_comparison(totals):
    for name, metrics in totals.items():
        if not metrics["mutants"]:
            continue
        rate = metrics["kill_rate"]
        kill_rate = f"{rate:.1%}" if rate is not None else (
            f"{metrics['kill_rate_lower']:.1%} to {metrics['kill_rate_upper']:.1%}"
        )
        wall = metrics.get("seconds_with_shared_preparation", metrics["seconds"])
        print(f"{name:>4}  {wall:.3f}s wall  {metrics['executions']:>2} JUnit runs  "
              f"{metrics['killed']}/{metrics['mutants']} killed ({kill_rate})", flush=True)


def run(settings):
    start = time.monotonic()
    deadline = Deadline(settings.budget)
    mode = "full" if settings.full else "partial"
    output = settings.output or ROOT / "results" / f"{mode}.json"
    cache = ROOT / ".cache"
    env = read_env(ROOT / ".env")
    qwen = settings.model == QWEN_MODEL
    rates, quote = (None, None) if qwen else api_budget(settings, env)
    if settings.quote_api:
        if qwen:
            print(f"{QWEN_MODEL} runs locally. Paid API cost: $0.00. No inference requests made.")
            return 0
        count = max_api_calls(settings)
        print(f"Estimated maximum for {settings.model}: ${quote} for up to {count} calls. No API calls made.")
        return 0
    jdk = find_jdk(settings.jdk)
    log = RunLog(ROOT / "ai_runs")
    student = (DecisionStudent(settings.decision_student, settings.student_base, settings.student_python,
                               settings.student_wsl_distro, ROOT, log.path / "distilbert-student.log")
               if settings.decision_student else None)
    local = None
    if qwen and not settings.offline:
        binary = settings.llama_server or env.get("QWEN3_SERVER_BINARY")
        weights = settings.gguf or env.get("QWEN3_MODEL_PATH")
        if not binary or not weights:
            raise ValueError("Specify --llama-server and --gguf or the QWEN3_SERVER_BINARY and QWEN3_MODEL_PATH variables")
        local = QwenLocal(binary, weights, log.path, settings.wsl_distro, settings.llama_library_path)
        rates = Decimal(0), Decimal(0)
        quote = Decimal("0.00")
    enabled = rates is not None
    provider = "llama.cpp" if local else ("openai" if enabled else None)
    prediction = Reasoning(env, settings.model, deadline, enabled, settings.prediction_threshold,
                           settings.max_prediction_calls, rates, log, local)
    reflection = Reasoning(env, settings.model, deadline, enabled, settings.prediction_threshold,
                           settings.max_reflection_calls, rates, log, local)
    policy = Reasoning(env, settings.model, deadline, enabled, settings.prediction_threshold,
                       settings.max_policy_calls, rates, log, local)
    report = {"mode": mode, "status": "running", "model": settings.model, "workers": settings.workers,
              "offline": not enabled, "model_provider": provider, "api_quote_usd": str(quote) if quote is not None else None,
              "decision_model": str(settings.decision_student) if student else settings.model,
              "test_prioritization_enabled": not settings.full and not settings.no_prioritization,
              "prediction_threshold_seconds": settings.prediction_threshold,
              "revision_set": settings.revision_set, "mutants_per_commit": settings.mutants_per_commit,
              "run_log": str(log.path), "scenarios": []}
    log.emit("run_started", mode=mode, model=settings.model, workers=settings.workers, offline=rates is None,
             scenario=settings.scenario, requested_mutants_per_commit=settings.mutants_per_commit,
             requested_commits=settings.commits, revision_set=settings.revision_set,
             api_quote_usd=report["api_quote_usd"],
             test_prioritization_enabled=report["test_prioritization_enabled"],
             prediction_threshold_seconds=settings.prediction_threshold,
             decision_model=report["decision_model"])
    artifacts = []
    pending = []
    history = {name: History() for name in METHODS}
    seen = {"raw": 0, "ai": 0}
    benchmark_start = None
    try:
        if student:
            student_start = time.monotonic()
            student.start()
            report["decision_model_startup_seconds"] = time.monotonic() - student_start
            log.emit("decision_model_ready", model="distilbert", startup_seconds=report["decision_model_startup_seconds"])
        if local:
            model_start = time.monotonic()
            local.start(Deadline(75))
            report["model_startup_seconds"] = time.monotonic() - model_start
            log.emit("local_model_ready", provider=provider, startup_seconds=report["model_startup_seconds"])
        if local or student:
            deadline.restart(settings.budget)
        benchmark_start = time.monotonic()
        junit = fetch(JUNIT, cache / "junit.jar", deadline)
        with ThreadPoolExecutor(max_workers=settings.workers) as pool, ThreadPoolExecutor(max_workers=1) as background:
            for scenario in SCENARIOS:
                if settings.scenario not in ("all", scenario.name):
                    continue
                case = {"name": scenario.name, "revisions": []}
                report["scenarios"].append(case)
                old = None
                for commit in revision_ids(scenario, settings.commits, settings.revision_set):
                    prepared = time.monotonic()
                    revision = prepare(scenario, commit, cache, junit, jdk, deadline, settings.workers,
                                       settings.mutants_per_commit)
                    if old:
                        set_diff(old, revision)
                    case_report = {"commit": commit, "diff": revision.diff, "dataset_preparation_seconds": time.monotonic() - prepared,
                                   "original_test_seconds_sum": sum(test.seconds for test in revision.coverage.values()),
                                   "mutants": len(revision.mutants), "tests": len(revision.tests), "methods": {}}
                    log.emit("revision_prepared", scenario=scenario.name, revision=commit,
                             parent=old.commit if old else None, mutants=[asdict(mutant) for mutant in revision.mutants],
                             original_tests={test: asdict(result) for test, result in revision.coverage.items()},
                             diff=revision.diff)
                    case["revisions"].append(case_report)
                    rows = {}
                    for method in METHODS:
                        pending = collect_reflections(pending)
                        metrics, pairs = run_revision(method, revision, old, history[method], prediction, settings, pool,
                                                      deadline, log, policy if method == "ai" else None, student)
                        case_report["methods"][method] = metrics
                        artifacts.append((metrics, pairs))
                        rows[method] = pairs
                        for pair in pairs:
                            log.emit("pair_result", strategy=method, pair=asdict(pair))
                        if method in seen:
                            seen[method] += metrics["executions"]
                            if method == "raw" or seen[method] >= settings.reflect_every:
                                seen[method] %= settings.reflect_every
                                job = submit_reflection(background, reflection, revision, pairs, history[method], settings,
                                                        metrics, method, log)
                                if job:
                                    pending.append(job)
                    evaluated = time.monotonic()
                    metrics, verified = evaluate(revision, rows, deadline, pool, log, settings.workers)
                    case_report["evaluation_seconds"] = time.monotonic() - evaluated
                    case_report["evaluation_executions"] = verified
                    for method, breakdown in metrics.items():
                        case_report["methods"][method].update(breakdown)
                    log.emit("revision_evaluated", revision=commit, evaluation_executions=verified, metrics=metrics)
                    log.flush()
                    timings = "  ".join(f"{name}={case_report['methods'][name]['seconds']:.3f}s/"
                                        f"{case_report['methods'][name]['executions']} runs" for name in METHODS)
                    print(f"{scenario.name} {commit[:8]}  {timings}", flush=True)
                    old = revision
            reflection_wait = time.monotonic()
            collect_reflections(pending, wait=True)
            report["background_reflection_wait_seconds"] = time.monotonic() - reflection_wait
        report["status"] = "complete"
    except TimeoutError as error:
        report["status"] = "budget_exhausted"
        log.emit("run_error", error=type(error).__name__, message=str(error))
    except Exception as error:
        report["status"] = "error"
        log.emit("run_error", error=type(error).__name__, message=str(error))
        raise
    finally:
        if benchmark_start is not None:
            report["benchmark_seconds"] = time.monotonic() - benchmark_start
        if local:
            local.close()
        if student:
            student.close()
        for metrics, pairs in artifacts:
            metrics["pairs"] = [asdict(row) for row in pairs]
        report["seconds"] = time.monotonic() - start
        report["prediction_api"] = prediction.stats(prediction.calls)
        report["reflection_api"] = reflection.stats(reflection.calls)
        report["policy_api"] = policy.stats(policy.calls)
        report["prediction_api"]["disabled_reason"] = prediction.disabled_reason
        report["reflection_api"]["disabled_reason"] = reflection.disabled_reason
        report["policy_api"]["disabled_reason"] = policy.disabled_reason
        report["warm_revision_totals"] = summarize(report["scenarios"])
        report["all_revision_totals"] = summarize(report["scenarios"], include_initial=True)
        revisions = [revision for case in report["scenarios"] for revision in case["revisions"]]
        report["dataset_totals"] = {"revisions": len(revisions),
                                    "distinct_mutants": sum(case["revisions"][0]["mutants"]
                                                            for case in report["scenarios"] if case["revisions"]),
                                    "change_revisions": sum("evaluation_seconds" in revision and index > 0
                                                            for case in report["scenarios"]
                                                            for index, revision in enumerate(case["revisions"])),
                                    "mutant_revision_instances": sum(revision["mutants"] for revision in revisions)}
        report["agent_activity"] = log.counts(METHODS)
        log.emit("run_finished", status=report["status"], seconds=report["seconds"], agent_activity=report["agent_activity"])
        log.flush()
        report_file(log.path / "report.json", report)
        report_file(output, report)
        print_comparison(report["warm_revision_totals"])
        print(f"{report['status']} in {report['seconds']:.2f}s. Report: {output}", flush=True)
        print(f"Run log: {log.path}", flush=True)
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    try:
        sys.exit(run(options()))
    except ValueError as error:
        sys.exit(str(error))
