"""Collect decision labels with local Qwen."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from dataset.commons_io import Deadline, JUNIT, SCENARIOS, fetch, find_jdk, prepare, set_diff
from pipeline.engine import run_revision
from pipeline.history import History
from pipeline.local_model import QWEN_MODEL, QwenLocal
from pipeline.policy import decision_options
from pipeline.reasoning import Reasoning
from pipeline.run_log import RunLog


ROOT = Path(__file__).resolve().parents[1]
SEED = 47


def actual_cases(revision, parent, history, local):
    settings = SimpleNamespace(no_prediction=False, no_reuse=False)
    options, evidence = decision_options(revision, parent, history, local, settings)
    return [(mutant, test, case) for key, (mutant, test, _, _) in options.items() for case in [evidence[key]]
            if case["infect"] > 0]


def samples(revision, inputs, rng):
    real = [entry for entry in inputs if len(entry[2]["allowed"]) > 1]
    rng.shuffle(real)
    selected = [("observed", mutant, test, evidence) for mutant, test, evidence in real[:72]]
    # These use real code and coverage with explicitly counterfactual execution
    # costs and audit histories. They exercise decisions absent in the fast pilot.
    profiles = (
        (1.08, 6, 0.84), (1.30, 35, 0.95), (1.50, 0, None),
        (2.0, 9, 0.72), (3.0, 50, 0.93), (5.0, 17, 0.83),
        (8.0, 50, 0.96), (18.0, 85, 0.98), (35.0, 70, 0.99),
    )
    rng.shuffle(inputs)
    for index in range(144):
        mutant, test, evidence = inputs[index % len(inputs)]
        ratio, audits, accuracy = profiles[index % len(profiles)]
        prediction_ms = rng.randint(20, 750)
        case = evidence | {"allowed": ["PREDICT", "EXECUTE"], "ms": round(prediction_ms * ratio),
                           "prediction_ms": prediction_ms, "prediction_validation_n": audits,
                           "prediction_accuracy": accuracy}
        selected.append(("counterfactual", mutant, test, case))
    return selected


def label_batch(revision, examples, teacher):
    keys, pairs, mutations, context = {}, {}, {}, {}
    names = list(revision.tests)
    for slot, (origin, mutant, test, case) in enumerate(examples):
        key = f"{slot}/{names.index(test)}"
        keys[key] = {"scenario": revision.scenario.name, "commit": revision.commit, "kind": origin,
                     "operator": mutant.operator, "mutant": mutant.identity, "test": test, "evidence": case}
        pairs[key] = [case["allowed"], case["reach"], case["infect"], case["prior"], case["ms"],
                      case["prediction_ms"], case["prediction_validation_n"], case["prediction_accuracy"]]
        mutations[str(slot)] = [mutant.method, mutant.original, mutant.replacement]
        context[key] = {"phase": "final decision; available context is included"}
    payload = {"pairs": pairs, "mutations": mutations, "context": context, "diff": revision.diff,
               "test_code": list(revision.tests.values()), "method_code": revision.methods}
    answers = teacher.decide(payload, revision.commit)
    return [row | {"label": answers[key] if answers.get(key) in row["evidence"]["allowed"] else None}
            for key, row in keys.items()]


def collect(args, log):
    deadline = Deadline(360)
    jdk = find_jdk(args.jdk)
    cache = ROOT / ".cache"
    junit = fetch(JUNIT, cache / "junit.jar", deadline)
    model = QwenLocal(args.llama_server, args.gguf, log.path, args.wsl_distro, args.llama_library_path)
    local = Reasoning({}, QWEN_MODEL, deadline, False, 0.8, 0)
    rng = Random(SEED)
    prepared = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for scenario in SCENARIOS:
            previous, current = (prepare(scenario, commit, cache, junit, jdk, deadline, 4)
                                 for commit in (scenario.parent, scenario.commit))
            set_diff(previous, current)
            history = History()
            settings = SimpleNamespace(full=True, confidence=0.9, audit_every=5, workers=4)
            run_revision("raw", previous, None, history, local, settings, workers, deadline)
            cases = samples(current, actual_cases(current, previous, history, local), rng)
            prepared.append((current, cases))
    rows = []
    try:
        model.start(deadline)
        teacher = Reasoning({}, QWEN_MODEL, deadline, True, 0.8, 50, log=log, transport=model)
        for revision, cases in prepared:
            batches = [cases[start:start + 18] for start in range(0, len(cases), 18)]
            with ThreadPoolExecutor(max_workers=3) as workers:
                for batch in workers.map(lambda group: label_batch(revision, group, teacher), batches):
                    rows.extend(batch)
            log.flush()
            print(revision.scenario.name, dict(Counter(row["label"] for row in rows
                  if row["scenario"] == revision.scenario.name)), flush=True)
        return rows, teacher.stats(teacher.calls)
    finally:
        model.close()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jdk")
    parser.add_argument("--llama-server")
    parser.add_argument("--gguf")
    parser.add_argument("--wsl-distro")
    parser.add_argument("--llama-library-path")
    args = parser.parse_args()
    if not args.llama_server or not args.gguf:
        parser.error("Supply local --llama-server and --gguf")
    log = RunLog(ROOT / "training_runs")
    print(f"Training log: {log.path}", flush=True)
    rows, stats = collect(args, log)
    with (log.path / "qwen_labels.jsonl").open("w", encoding="utf-8") as labels:
        for row in rows:
            labels.write(json.dumps(row, ensure_ascii=False) + "\n")
    valid = [row for row in rows if row["label"] is not None]
    report = {"teacher": QWEN_MODEL, "total_examples": len(rows), "unlabeled": len(rows) - len(valid),
              "teacher_distribution": dict(Counter(row["label"] for row in valid)),
              "teacher_inference": stats, "teacher_cost_usd": 0.0}
    save(log.path / "teacher_report.json", report)
    print(f"Saved Qwen labels to {log.path / 'qwen_labels.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
