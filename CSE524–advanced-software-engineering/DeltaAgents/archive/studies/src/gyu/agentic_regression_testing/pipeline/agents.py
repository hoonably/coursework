"""Lightweight decision agents and context retrieval."""

from dataclasses import asdict
from statistics import median
import math
import re


class ContextAgent:
    def __init__(self, llm=None, log=None):
        self.llm = llm
        self.log = log
        self.cache = {}

    @staticmethod
    def candidates(revision, mutant, test, request):
        terms = set(re.findall(r"[A-Za-z_]\w*", request))
        candidates = revision.methods | {"test": revision.tests[test]}
        selected = sorted(candidates.items(), key=lambda item: -len(terms & set(re.findall(r"\w+", item[1]))))
        target = revision.methods[mutant.method]
        calls = sorted(set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", target)) - {"if", "for", "while", "switch"})
        fields = [line.strip() for line in revision.target.splitlines()
                  if re.match(r"^    private .*;\s*$", line) and "(" not in line]
        return {"related_methods": {name: code[:1200] for name, code in selected[:4]},
                   "fields": fields[:12], "calls_from_mutation_method": calls, "diff": revision.diff[:2500]}

    def collect_batch(self, revision, requests):
        pending = {}
        results = {}
        keys = {}
        for pair, (mutant, test, request) in requests.items():
            key = revision.commit, mutant.identity, test, request
            keys[pair] = key
            if key in self.cache:
                results[pair] = self.cache[key]
            else:
                pending[pair] = {"request": request, **self.candidates(revision, mutant, test, request)}
        for start in range(0, len(pending), 2):
            group = dict(list(pending.items())[start:start + 2])
            compact = {pair: data | {"related_methods": {name: code[:450] for name, code in data["related_methods"].items()},
                                     "diff": data["diff"][:1000]} for pair, data in group.items()}
            ranked = self.llm.select_context(compact, revision.commit) if self.llm and self.llm.can_call else {}
            for pair, data in group.items():
                methods = data["related_methods"]
                chosen = ranked.get(pair)
                source = "llm" if (isinstance(chosen, list) and 0 < len(chosen) <= 3
                                   and all(isinstance(name, str) and name in methods for name in chosen)) else "local_fallback"
                if source == "local_fallback":
                    chosen = list(methods)[:3]
                context = {name: value for name, value in data.items() if name != "request"}
                context["related_methods"] = {name: methods[name] for name in chosen}
                results[pair] = self.cache[keys[pair]] = context
                if self.log:
                    if source == "llm" and self.llm.logit_enabled is True:
                        source = "llm_logprobs"
                    self.log.emit("agent", strategy="ai", agent="context", source=source, revision=revision.commit,
                                  mutant=keys[pair][1], test=keys[pair][2], request=data["request"], context=context)
        return results


class PrioritizationAgent:
    @staticmethod
    def score(revision, mutant, test, history):
        original = revision.coverage[test]
        # Original execution provides exact local RIP for these pure replacements.
        witnesses = history.similar(revision, mutant, test)
        kills, weight = 1.0, 2.0
        predicted_seconds = [original.seconds]
        for similarity, row in witnesses:
            weight += similarity
            kills += similarity * (row.actual == "K")
            if row.rip.get("infection") is True:
                kills += 0.1 * similarity
                weight += 0.1 * similarity
            if row.test == test and row.seconds > 0:
                predicted_seconds.append(row.seconds)
        reach = math.log1p(original.visits[mutant.slot])
        infection = 1.0 if original.infections[mutant.slot] else 0.05
        change = 0.9 if mutant.method == "read()" and revision.diff else 1
        return change * infection * (kills / weight + 0.02 * reach) / max(0.001, median(predicted_seconds))


def can_reuse(old, current, test, row, relax):
    if old is None or row is None or old.test_source != current.test_source or old.dependency != current.dependency:
        return False
    if row.origin is None or test not in old.tests or test not in current.tests:
        return False
    if old.target == current.target:
        return True
    old_method = old.methods["read()"]
    new_method = current.methods["read()"]
    if old.target.replace(old_method, "", 1) != current.target.replace(new_method, "", 1):
        return False
    if old.coverage[test].entered_single == 0 and current.coverage[test].entered_single == 0 and row.entered_single == 0:
        return True
    if relax:
        # Scoped equivalence proof for a Java if whose only then-statement
        # returns. Moving the else body to fall-through preserves both branches.
        pattern = r"(\n            if \([^\n]+\) \{\n                return [^\n;]+;\n)            } else \{\n((?:                [^\n]*\n)+)            }\n"
        def lift(match):
            body = "".join(line[4:] + "\n" for line in match[2].splitlines())
            return match[1] + "            }\n" + body
        lifted, count = re.subn(pattern, lift, old_method)
        return count == 1 and lifted == new_method
    return False


class DecisionAgent:
    @staticmethod
    def execution_estimate(revision, test, precedent):
        return precedent.seconds if precedent and precedent.seconds > 0 else revision.coverage[test].seconds

    @staticmethod
    def choose(strategy, revision, old, mutant, test, precedent, llm, allow_prediction, no_reuse,
               prediction_threshold=None):
        if strategy == "raw":
            return "EXECUTE", "baseline"
        clean = revision.coverage[test]
        if clean.visits[mutant.slot] == 0:
            return "SKIP", "uncovered"
        if not no_reuse and can_reuse(old, revision, test, precedent, relax=strategy == "ai"):
            return "REUSE", "matching CFG return node and test with unchanged execution impact"
        if strategy == "ai":
            if clean.infections[mutant.slot] == 0:
                return "SKIP", "replacement equals original at every visit"
            estimate = DecisionAgent.execution_estimate(revision, test, precedent)
            if allow_prediction and llm.can_call:
                threshold = llm.estimate if prediction_threshold is None else prediction_threshold
                if estimate > threshold:
                    return "PREDICT", "estimated execution exceeds prediction threshold"
        return "EXECUTE", "requires observation"


def case_payload(revision, mutant, test, history):
    evidence = []
    for similarity, row in history.similar(revision, mutant, test):
        evidence.append({"similarity": similarity, "revision": row.revision, "test": row.test,
                         "actual": row.actual, "rip": row.rip, "feedback": row.feedback})
    return {"mutation": asdict(mutant), "mutation_method": revision.methods[mutant.method],
            "test_method": revision.tests[test], "diff": revision.diff[:3500], "history": evidence}
