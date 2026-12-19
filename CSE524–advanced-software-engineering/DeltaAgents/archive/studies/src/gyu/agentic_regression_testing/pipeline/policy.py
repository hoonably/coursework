"""Prompt construction and validation for LLM planning."""

from concurrent.futures import ThreadPoolExecutor

from pipeline.agents import DecisionAgent


MUTANTS_PER_BATCH = 20


def groups(revision):
    for start in range(0, len(revision.mutants), MUTANTS_PER_BATCH):
        yield revision.mutants[start:start + MUTANTS_PER_BATCH]


def parallel(infer, payloads, commit):
    with ThreadPoolExecutor(max_workers=5) as pool:
        responses = pool.map(lambda payload: infer(payload, commit), payloads)
        return {key: value for response in responses for key, value in response.items()}


def decision_options(revision, old, history, prediction, settings):
    options = {}
    evidence = {}
    prediction_threshold = getattr(settings, "prediction_threshold", None)
    audits = [row for row in history.rows if row.actual and row.predicted and row.rip.get("prediction_audited")]
    accuracy = (sum(row.actual == row.predicted["result"] for row in audits) / len(audits)) if audits else None
    for mutant in revision.mutants:
        for index, test in enumerate(revision.tests):
            key = f"{mutant.slot}/{index}"
            previous = history.precedent(old, mutant, test)
            action, reason = DecisionAgent.choose("ai", revision, old, mutant, test, previous, prediction,
                                                  not settings.no_prediction, settings.no_reuse, prediction_threshold)
            allowed = [action]
            if action == "REUSE" or (action == "PREDICT" and prediction_threshold is None):
                allowed.append("EXECUTE")
            probe = revision.coverage[test]
            evidence[key] = {
                "t": test, "allowed": allowed, "reach": probe.visits[mutant.slot],
                "infect": probe.infections[mutant.slot],
                "prior": previous.outcome if previous and previous.origin else None,
                "ms": round(1000 * DecisionAgent.execution_estimate(revision, test, previous)),
                "prediction_ms": round(1000 * prediction.estimate),
                "prediction_validation_n": len(audits), "prediction_accuracy": accuracy,
            }
            options[key] = (mutant, test, action, reason)
    return options, evidence


def decide(revision, old, history, prediction, settings, llm, context, student=None):
    options, evidence = decision_options(revision, old, history, prediction, settings)
    if student is not None:
        eligible = [(key, {"mutant": mutant.identity, "operator": mutant.operator, "test": test, "evidence": evidence[key]})
                    for key, (mutant, test, _, _) in options.items() if len(evidence[key]["allowed"]) > 1]
        inferred = dict(zip((key for key, _ in eligible), student.predict_many([row for _, row in eligible]), strict=True))
        decisions = {}
        for key, (mutant, test, fallback, reason) in options.items():
            action = inferred.get(key)
            decisions[mutant.slot, test] = (
                (action, "DistilBERT selected an allowed action", "student_distilbert")
                if action in evidence[key]["allowed"] else
                (fallback, reason, "local_fallback" if key in inferred else "constraint")
            )
        return decisions
    model = {}
    if llm is not None and llm.can_call:
        revision_code = {"test_names": list(revision.tests),
                         "test_code": [code[:320] for code in revision.tests.values()],
                         "method_code": {name: text[:540] for name, text in revision.methods.items()},
                         "diff": revision.diff[:1100]}
        packed = {key: [item["allowed"], item["reach"], item["infect"], item["prior"], item["ms"], item["prediction_ms"],
                        item["prediction_validation_n"], item["prediction_accuracy"]]
                  for key, item in evidence.items()}
        payloads = []
        for mutants in groups(revision):
            slots = {mutant.slot for mutant in mutants}
            payloads.append(revision_code | {
                "pairs": {key: packed[key] for key, entry in options.items() if entry[0].slot in slots},
                "mutations": {str(mutant.slot): [mutant.method, mutant.original, mutant.replacement] for mutant in mutants},
            })
        model = parallel(llm.decide, payloads, revision.commit)
        requests = {key: (options[key][0], options[key][1], answer["context_request"][:350])
                    for key, answer in model.items() if key in options and isinstance(answer, dict)
                    and len(evidence[key]["allowed"]) > 1
                    and isinstance(answer.get("context_request"), str) and answer["context_request"].strip()}
        if requests:
            extra = context.collect_batch(revision, dict(list(requests.items())[:1]))
            for key, details in extra.items():
                if not llm.can_call:
                    break
                followup = llm.decide({"pairs": {key: packed[key]}, "context": {key: details}}, revision.commit)
                model.update(followup)
    decisions = {}
    for key, (mutant, test, fallback, reason) in options.items():
        answer = model.get(key)
        logit = llm is not None and llm.logit_enabled is True
        if isinstance(answer, str) and answer in evidence[key]["allowed"]:
            decisions[mutant.slot, test] = (answer, "LLM selected an allowed action", "llm_logprobs" if logit else "llm")
        else:
            source = "constraint" if logit and len(evidence[key]["allowed"]) == 1 else "local_fallback"
            decisions[mutant.slot, test] = (fallback, reason, source)
    return decisions


def rank(revision, scores, decisions, llm):
    if llm is None or not llm.can_call:
        return {}
    test_names = list(revision.tests)
    orders = {}
    for mutant in revision.mutants:
        tests = []
        for test in test_names:
            probe = revision.coverage[test]
            tests.append([round(scores[mutant.slot][test], 4), round(probe.seconds * 1000),
                          probe.visits[mutant.slot], probe.infections[mutant.slot], decisions[mutant.slot, test][0]])
        orders[str(mutant.slot)] = {"mutation": mutant.replacement, "tests": tests}
    payloads = [{"test_names": test_names, "mutants": {str(mutant.slot): orders[str(mutant.slot)] for mutant in batch}}
                for batch in groups(revision)]
    result = parallel(llm.prioritize, payloads, revision.commit)
    return {key: {test_names[test]: len(order) - index for index, test in enumerate(order)}
            for key, order in result.items() if key in orders and isinstance(order, list)
            and len(order) == len(test_names) and all(type(test) is int for test in order)
            and set(order) == set(range(len(test_names)))}
