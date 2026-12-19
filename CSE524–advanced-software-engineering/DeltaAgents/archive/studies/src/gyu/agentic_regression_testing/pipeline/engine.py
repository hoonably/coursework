"""Revision execution, batched inference and independent evaluation."""

from collections import Counter
from dataclasses import asdict
import time

from dataset.commons_io import execute, execute_batch
from pipeline.agents import ContextAgent, DecisionAgent, PrioritizationAgent, case_payload
from pipeline.history import Pair
from pipeline.policy import decide, rank
from pipeline.reasoning import parse_prediction


def schedule(pool, revision, requests, deadline, workers):
    items = list(requests.items())
    size = min(24, max(1, (len(items) + workers - 1) // workers))
    tasks = []
    for start in range(0, len(items), size):
        batch = items[start:start + size]
        keys = [key for key, _ in batch]
        tests = [(test, mutant) for _, (mutant, test) in batch]
        if len(tests) == 1:
            test, mutant = tests[0]
            future = pool.submit(execute, revision, test, deadline, mutant)
        else:
            future = pool.submit(execute_batch, revision, tests, deadline)
        tasks.append((keys, future))
    return tasks


def completed(tasks):
    for keys, future in tasks:
        results = future.result()
        yield from zip(keys, results if isinstance(results, list) else [results])


def rip_for(revision, mutant, test, actual=None):
    clean = revision.coverage[test]
    visits, infections = clean.visits[mutant.slot], clean.infections[mutant.slot]
    return {"reachability": visits > 0, "visits": visits, "infection": infections > 0,
            "infections": infections, "propagation": actual == "K" if actual else (False if not infections else None)}


def predict_batch(revision, requests, history, llm, context, log):
    cases = {key: case_payload(revision, mutant, test, history) for key, (mutant, test) in requests.items()}
    predictions = {}
    for start in range(0, len(cases), 3):
        batch = dict(list(cases.items())[start:start + 3])
        response = llm.predict(batch, revision.commit)
        predictions.update(response)
        if log:
            source = ("llm_logprobs" if llm.logit_enabled is True else "llm") if response else "no_response"
            log.emit("agent", strategy="ai", agent="prediction", source=source,
                     revision=revision.commit, cases=batch)
    extra = {}
    for key, (mutant, test) in requests.items():
        request = predictions.get(key, {}).get("context_request")
        if isinstance(request, str) and request.strip():
            extra[key] = (mutant, test, request[:350])
    if extra:
        for key, details in context.collect_batch(revision, extra).items():
            predictions.update(llm.predict({key: cases[key] | {"context": details}}, revision.commit))
    return {key: parse_prediction(predictions.get(key, {})) for key in requests}


def run_revision(strategy, revision, old, history, llm, settings, pool, deadline, log=None, policy_llm=None,
                 decision_student=None):
    start = time.monotonic()
    baseline_calls = len(llm.calls)
    initial_policy_calls = len(policy_llm.calls) if policy_llm else 0
    context = ContextAgent(policy_llm, log)
    policy_seconds = 0.0
    actual_wall = 0.0
    statements = {}
    test_orders = {}
    decision_start = time.monotonic()
    decisions = decide(revision, old, history, llm, settings, policy_llm, context,
                       decision_student) if strategy == "ai" else {}
    decision_seconds = time.monotonic() - decision_start
    prioritize = not settings.full and not getattr(settings, "no_prioritization", False)
    scores = {}
    model_ranks = {}
    if strategy == "ai" and prioritize:
        scores = {mutant.slot: {test: PrioritizationAgent.score(revision, mutant, test, history) for test in revision.tests}
                  for mutant in revision.mutants}
        model_ranks = rank(revision, scores, decisions, policy_llm)
    for mutant in revision.mutants:
        options = []
        for test in revision.tests:
            precedent = history.precedent(old, mutant, test)
            if strategy == "ai":
                decision, reason, source = decisions[mutant.slot, test]
                if log:
                    log.emit("agent", strategy=strategy, agent="decision", source=source, revision=revision.commit,
                             mutant=mutant.identity, test=test, decision=decision, reason=reason)
            else:
                decision, reason = DecisionAgent.choose(strategy, revision, old, mutant, test, precedent, llm, False, False)
                source = "baseline"
            row = Pair(revision.commit, mutant.identity, test, decision, reason, source=source,
                       rip=rip_for(revision, mutant, test))
            if decision == "REUSE":
                row.reused, row.origin, row.entered_single = precedent.outcome, precedent.origin, precedent.entered_single
                row.rip["propagation"] = row.reused == "K"
            elif decision == "SKIP":
                row.inferred = "N"
            options.append(row)
        if prioritize and strategy != "raw":
            model_order = model_ranks.get(str(mutant.slot))
            order = model_order or scores.get(mutant.slot, {})
            options.sort(key=lambda row: (
                row.confirmed_kill,
                order[row.test] if strategy == "ai" else (
                    (history.precedent(old, mutant, row.test) or row).outcome == "K",
                    revision.coverage[row.test].visits[mutant.slot],
                ),
            ), reverse=True)
            if log and strategy == "ai":
                logit = policy_llm is not None and policy_llm.logit_enabled is True
                source = ("llm_logprobs" if logit else "llm") if model_order else "local_fallback"
                if logit and not model_order and sum(row.decision in ("EXECUTE", "PREDICT") for row in options) < 2:
                    source = "constraint"
                log.emit("agent", strategy=strategy, agent="prioritization", source=source,
                         revision=revision.commit, mutant=mutant.identity, test_order=[row.test for row in options], scores=order)
        test_orders[str(mutant.slot)] = [row.test for row in options]
        statements[mutant.slot] = iter(options)
    policy_seconds += time.monotonic() - start

    rows = []
    stopped = set()
    prediction_index = 0
    floor = history.confidence_floor(settings.confidence)
    fixed_prediction_threshold = getattr(settings, "prediction_threshold", None) is not None
    while statements:
        wave_start = time.monotonic()
        pending = {}
        remaining = {}
        for mutant in revision.mutants:
            options = statements.get(mutant.slot)
            if options is None:
                continue
            for row in options:
                if mutant.slot in stopped:
                    row.decision, row.reason = "SKIP", "confirmed early kill"
                    row.reused, row.origin, row.entered_single, row.inferred = None, None, None, None
                    row.rip = rip_for(revision, mutant, row.test)
                rows.append(row)
                if row.decision in ("EXECUTE", "PREDICT"):
                    pending[str(mutant.slot)] = mutant, row
                    remaining[mutant.slot] = options
                    break
                if not settings.full and row.confirmed_kill:
                    stopped.add(mutant.slot)
        statements = remaining
        for mutant, row in pending.values():
            if row.decision != "PREDICT":
                continue
            if not llm.can_call:
                row.decision, row.reason = "EXECUTE", "prediction call unavailable"
            elif not fixed_prediction_threshold:
                precedent = history.precedent(old, mutant, row.test)
                estimate = DecisionAgent.execution_estimate(revision, row.test, precedent)
                if estimate <= llm.estimate:
                    row.decision, row.reason = "EXECUTE", "updated inference cost gate"
        policy_seconds += time.monotonic() - wave_start

        to_predict = {key: (mutant, row.test) for key, (mutant, row) in pending.items() if row.decision == "PREDICT"}
        execution_start = time.monotonic()
        workers = getattr(settings, "workers", 1)
        direct = {key: (mutant, row.test) for key, (mutant, row) in pending.items() if key not in to_predict}
        jobs = schedule(pool, revision, direct, deadline, workers)
        predictions = predict_batch(revision, to_predict, history, llm, context, log) if to_predict else {}
        verification = {}
        for key, prediction in predictions.items():
            mutant, row = pending[key]
            prediction_index += 1
            if prediction:
                row.predicted = asdict(prediction)
            if prediction and prediction.confidence >= floor and prediction_index % settings.audit_every:
                row.inferred = prediction.result
            else:
                if prediction and prediction.confidence >= floor:
                    row.rip["prediction_audited"] = True
                verification[key] = mutant, row.test
        jobs.extend(schedule(pool, revision, verification, deadline, workers))
        for key, actual in completed(jobs):
            mutant, row = pending[key]
            if log:
                log.emit("junit_execution", strategy=strategy, revision=revision.commit, mutant=mutant.identity,
                         test=row.test, execution=asdict(actual))
            row.actual, row.seconds, row.entered_single, row.error = (
                actual.result, actual.seconds, actual.entered_single, actual.details if actual.result is None else ""
            )
            if actual.result:
                row.origin = revision.commit
                row.rip["propagation"] = actual.result == "K"
            if not settings.full and row.confirmed_kill:
                stopped.add(mutant.slot)
        if jobs:
            execution_window = time.monotonic() - execution_start
            actual_wall += execution_window

    report = {"revision": revision.commit, "parent": old.commit if old else None, "diff": revision.diff,
              "seconds": time.monotonic() - start, "policy_seconds": policy_seconds,
              "decision_seconds": decision_seconds if strategy == "ai" else None,
              "execution_window_seconds": actual_wall, "test_orders": test_orders,
              "executions": sum(row.seconds > 0 for row in rows), "execution_seconds_sum": sum(row.seconds for row in rows),
              "decisions": dict(Counter(row.decision for row in rows)),
              "accepted_predictions": sum(row.decision == "PREDICT" and row.inferred is not None for row in rows),
              "reuses": sum(row.reused is not None for row in rows),
              "llm": llm.stats(llm.calls[baseline_calls:] +
                               (policy_llm.calls[initial_policy_calls:] if policy_llm else []))}
    history.add(revision.commit, rows)
    return report, rows


def reflection_cases(revision, rows, history, batch_size):
    priority = []
    earlier = {(row.mutant, row.test) for row in history.rows if row.actual and row.revision != revision.commit}
    for row in rows:
        if row.actual is None:
            continue
        wrong = bool(row.predicted and row.predicted["result"] != row.actual)
        uncertain = bool(row.predicted and row.predicted["confidence"] < 0.9)
        first = (row.mutant, row.test) not in earlier
        if wrong or uncertain or first:
            priority.append((4 * wrong + 2 * uncertain + first, row))
    if not priority:
        priority = [(0, row) for row in rows if row.actual][:1]
    priority.sort(key=lambda entry: -entry[0])
    cases = {}
    reviewed = {}
    for _, row in priority[:batch_size]:
        mutant = next(mutant for mutant in revision.mutants if mutant.identity == row.mutant)
        key = f"{mutant.slot}/{row.test}"
        row.feedback["observed_rip"] = f"reached={row.rip['reachability']}, infected={row.rip['infection']}, killed={row.actual == 'K'}"
        if row.predicted:
            row.feedback["prediction_correct"] = row.actual == row.predicted["result"]
        case = case_payload(revision, mutant, row.test, history)
        cases[key] = case | {"decision": row.decision, "prediction": row.predicted, "actual": row.actual, "rip": row.rip}
        reviewed[key] = row
    return cases, reviewed


def apply_feedback(rows, feedback):
    fields = {"reachability", "infection", "propagation", "decision_feedback",
              "prediction_feedback", "prioritization_feedback", "reuse_conditions"}
    for key, row in rows.items():
        model = feedback.get(key, {})
        if isinstance(model, dict):
            row.feedback.update({field: model[field][:450] for field in fields & model.keys()
                                 if isinstance(model[field], str)})


def evaluate(revision, methods, deadline, pool, log=None, workers=4):
    raw = {(row.mutant, row.test): row.actual for row in methods["raw"] if row.actual}
    lookup = {mutant.identity: mutant for mutant in revision.mutants}
    needed = {(row.mutant, row.test) for rows in methods.values() for row in rows
              if row.reused is not None or row.predicted is not None} - raw.keys()
    jobs = schedule(pool, revision, {key: (lookup[key[0]], key[1]) for key in sorted(needed)}, deadline, workers)
    for key, value in completed(jobs):
        if log:
            log.emit("junit_execution", strategy="evaluation", revision=revision.commit, mutant=key[0],
                     test=key[1], execution=asdict(value))
        if value.result:
            raw[key] = value.result
    raw_kills = {mutant for (mutant, _), result in raw.items() if result == "K"}
    baseline_score = score(revision, methods["raw"])
    outcomes = {}
    for name, rows in methods.items():
        confirmed = {row.mutant for row in rows if row.confirmed_kill}
        metrics = {"mutation_score": score(revision, rows)}
        current_score = metrics["mutation_score"]
        metrics["mutation_score_difference"] = (current_score["lower"] - baseline_score["lower"]
                                                  if current_score["unknown"] == baseline_score["unknown"] == 0 else None)
        metrics["confirmed_mutant_kill_agreement"] = sum(
            (mutant.identity in raw_kills) == (mutant.identity in confirmed)
            for mutant in revision.mutants
        ) if baseline_score["unknown"] == 0 else None
        for metric in ("predicted", "reused"):
            expected = [(row.predicted["result"] if metric == "predicted" else row.reused,
                         raw.get((row.mutant, row.test))) for row in rows if getattr(row, metric) is not None]
            verified = [(guess, truth) for guess, truth in expected if truth is not None]
            correct = sum(guess == truth for guess, truth in verified)
            metrics[metric + "_accuracy"] = {"correct": correct, "verified": len(verified), "total": len(expected),
                                              "accuracy": correct / len(verified) if verified else None}
        outcomes[name] = metrics
    return outcomes, len(needed)


def score(revision, rows):
    killed = {row.mutant for row in rows if row.outcome == "K"}
    unknown = {row.mutant for row in rows if row.outcome is None} - killed
    total = len(revision.mutants)
    return {"killed": len(killed), "unknown": len(unknown), "total": total,
            "lower": len(killed) / total, "upper": (len(killed) + len(unknown)) / total}
