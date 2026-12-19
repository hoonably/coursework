"""Encode bounded agent choices as single-token classifications."""

from string import ascii_uppercase
import json


ACTIONS = {"A": "EXECUTE", "B": "REUSE", "C": "PREDICT", "D": "SKIP", "E": "CONTEXT"}


def best(scores, allowed):
    valid = [(label, scores[label]) for label in allowed if label in scores]
    return max(valid, key=lambda item: item[1])[0] if valid else None


def decisions(client, data, revision):
    prompts = {}
    allowed = {}
    for key, (options, visits, infections, previous, milliseconds, *extra) in data["pairs"].items():
        if len(options) <= 1:
            continue
        mutant_slot, test_index = key.split("/")
        mutation = data.get("mutations", {}).get(mutant_slot, [])
        context = data.get("context", {}).get(key)
        labels = {label: action for label, action in ACTIONS.items()
                  if action in options or (action == "CONTEXT" and context is None)}
        allowed[key] = labels
        test_code = data.get("test_code", [])
        methods = data.get("method_code", {})
        method = methods.get(mutation[0], "") if mutation else ""
        prompts[key] = (
            f"Allowed options: {labels}\nMutation: {mutation}\nTest visits: {visits}; infections: {infections}; "
            f"previous outcome: {previous}; estimated execution milliseconds: {milliseconds}; "
            f"estimated prediction milliseconds: {extra[0] if extra else 'unknown'}.\n"
            f"Prior prediction audit count and accuracy: {extra[1:3] or 'unknown'}.\n"
            f"Target: {method[:290]}\nJUnit: {test_code[int(test_index)][:220] if test_code else ''}\n"
            f"Revision change: {data.get('diff', '')[:230]}\nAdditional context: {json.dumps(context)[:1100]}\n"
            "Choose the safest action with the least latency. A verified reusable result already exists when REUSE is allowed. "
            "For PREDICT versus EXECUTE, weigh validated predictive accuracy against relative cost. "
            "Prefer execution if the savings are small or evidence for prediction is weak. "
            "Request context only if required to choose among allowed actions. Answer with exactly one option letter."
        )
    scores = client.classify("decision", "You select actions for mutation-test pairs.", prompts, revision)
    results = {}
    for key, labels in allowed.items():
        label = best(scores.get(key, {}), labels)
        if label is None:
            continue
        action = labels[label]
        results[key] = ({"context_request": "Return value behavior and test assertions"} if action == "CONTEXT" else action)
    return results


def prioritizations(client, data, revision):
    prompts = {}
    labels = {}
    for key, mutant in data["mutants"].items():
        candidates = {ascii_uppercase[i]: i for i, test in enumerate(mutant["tests"])
                      if test[4] in ("EXECUTE", "PREDICT")}
        if len(candidates) < 2:
            continue
        labels[key] = candidates
        tests = "\n".join(f"{label}. {data['test_names'][i]} {mutant['tests'][i][:4]}"
                          for label, i in candidates.items())
        prompts[key] = (f"Mutation: {mutant['mutation']}\n"
                        f"Test rows [prior score, milliseconds, visits, infections]:\n{tests}\n"
                        "Choose the test most likely to kill the mutant at low runtime. Answer with one letter.")
    scores = client.classify("prioritization", "You rank mutation tests using option-token probabilities.", prompts, revision)
    orders = {}
    for key, candidates in labels.items():
        observed = scores.get(key, {})
        if not any(label in observed for label in candidates):
            continue
        ranked = sorted(candidates, key=lambda label: -observed.get(label, 0))
        order = [candidates[label] for label in ranked]
        orders[key] = order + [index for index in range(len(data["test_names"])) if index not in order]
    return orders


def predictions(client, cases, revision):
    prompts = {key: ("A: JUnit kills the mutation. B: JUnit passes with the mutation. "
                     "C: Need more code context to tell. Answer with one letter.\n" +
                     json.dumps(value, ensure_ascii=False, separators=(",", ":"))[:3300])
               for key, value in cases.items()}
    scores = client.classify("prediction", "Predict mutation-testing results using the evidence.", prompts, revision)
    results = {}
    for key, score in scores.items():
        label = best(score, "AB" if "context" in cases[key] else "ABC")
        if label == "C":
            results[key] = {"context_request": "Mutation-side dependencies and test assertions"}
        elif label in ("A", "B") and "A" in score and "B" in score and score["A"] + score["B"] > 0:
            confidence = score[label] / (score["A"] + score["B"])
            results[key] = {"result": "K" if label == "A" else "N", "confidence": confidence,
                            "rationale": f"Class-token probabilities K={score['A']:.4f}, N={score['B']:.4f}"}
    return results


def contexts(client, cases, revision):
    labels = {key: dict(zip(ascii_uppercase, case["related_methods"])) for key, case in cases.items()}
    prompts = {key: f"Requested information: {case['request']}\nCandidates:\n" +
                    "\n".join(f"{label}. {name}: {case['related_methods'][name]}"
                              for label, name in labels[key].items()) + "\nReturn the single best candidate letter."
               for key, case in cases.items() if labels[key]}
    scores = client.classify("context", "You retrieve the most relevant existing method.", prompts, revision)
    results = {}
    for key, score in scores.items():
        label = best(score, labels[key])
        if label is not None:
            results[key] = [labels[key][label]]
    return results
