"""Fit a DistilBERT decision head from Qwen-labeled cases."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from random import Random
import time

import torch
from torch import nn

from pipeline.decision_student import ACTIONS, FEATURE_VERSION
from training.distilbert import BASE_MODEL, BASE_REVISION, MAX_LENGTH, Encoder, allowed_mask, inference


SEED = 47


def fit(encoded, rows, candidates):
    groups = defaultdict(list)
    for index in candidates:
        groups[rows[index]["label"]].append(index)
    if set(groups) != set(ACTIONS):
        raise ValueError(f"Each training split needs all Qwen labels; found {dict(Counter(rows[i]['label'] for i in candidates))}")
    rng = Random(SEED)
    floor = min(map(len, groups.values()))
    selected = []
    for label in ACTIONS:
        observed = [i for i in groups[label] if rows[i]["kind"] == "observed"]
        simulated = [i for i in groups[label] if rows[i]["kind"] != "observed"]
        real_count = min(floor, len(observed))
        selected.extend(rng.sample(observed, real_count))
        selected.extend(rng.sample(simulated, floor - real_count))
    tensor = encoded[selected]
    mask = allowed_mask([rows[i] for i in selected])
    targets = torch.tensor([ACTIONS.index(rows[i]["label"]) for i in selected])
    strata = [(rows[i]["kind"], rows[i]["label"]) for i in selected]
    frequencies = Counter(strata)
    # Preserve scarce observed EXECUTE examples and temper their imbalance
    # against the two much larger sources of execution and reuse labels.
    weights = torch.tensor([1 / math.sqrt(frequencies[group]) for group in strata])
    torch.manual_seed(SEED)
    head = nn.Linear(tensor.shape[1], len(ACTIONS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.012, weight_decay=0.03)
    for _ in range(35):
        for batch in torch.randperm(len(selected)).split(48):
            optimizer.zero_grad()
            logits = head(tensor[batch]).masked_fill(~mask[batch], -torch.inf)
            losses = nn.functional.cross_entropy(logits, targets[batch], reduction="none")
            loss = (losses * weights[batch]).sum() / weights[batch].sum()
            loss.backward()
            optimizer.step()
    head.eval()
    return head, dict(Counter(rows[i]["label"] for i in selected))


def metrics(head, encoded, rows, indices):
    observed = [rows[index] for index in indices]
    options = [ACTIONS[index] for index in inference(head, encoded[indices], observed)]
    labels = Counter(row["label"] for row in observed)
    confusion = defaultdict(Counter)
    for row, predicted in zip(observed, options, strict=True):
        confusion[row["label"]][predicted] += 1
    metrics = {
        "n": len(indices), "teacher_labels": dict(labels), "student_actions": dict(Counter(options)),
        "accuracy": sum(confusion[label][label] for label in labels) / len(indices),
        "balanced_accuracy": sum(confusion[label][label] / n for label, n in labels.items()) / len(labels),
        "first_allowed_baseline_accuracy": sum(row["label"] == row["evidence"]["allowed"][0] for row in observed) / len(observed),
        "recall": {label: confusion[label][label] / n for label, n in labels.items()},
        "confusion": {label: dict(values) for label, values in confusion.items()},
    }
    return metrics


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--base", default=BASE_MODEL, help="Local pinned DistilBERT snapshot")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("models/decision_distilbert.json"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    labels = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines()]
    rows = [row for row in labels if row["label"] is not None]
    report = {"teacher": "Qwen3-8B Q4_K_M", "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
              "encoder_frozen": True, "weights": str(args.output), "total_labeled": len(rows),
              "unlabeled": len(labels) - len(rows), "validation": [],
              "teacher_label_distribution": dict(Counter(row["label"] for row in rows)),
              "teacher_label_distribution_by_kind": {
                  kind: dict(Counter(row["label"] for row in rows if row["kind"] == kind))
                  for kind in ("observed", "counterfactual")}}
    start = time.monotonic()
    encoder = Encoder(args.base, args.threads)
    encoded = encoder.encode(rows)
    report["encoding_seconds"] = time.monotonic() - start
    print(f"Encoded {len(rows)} Qwen-labeled cases in {report['encoding_seconds']:.2f}s", flush=True)
    for scenario in sorted({row["scenario"] for row in rows}):
        held_out = [index for index, row in enumerate(rows) if row["scenario"] == scenario]
        train = [index for index, row in enumerate(rows) if row["scenario"] != scenario]
        head, distribution = fit(encoded, rows, train)
        split = {"held_out_scenario": scenario, "training_distribution": distribution}
        for kind in ("observed", "counterfactual"):
            split[kind] = metrics(head, encoded, rows, [index for index in held_out if rows[index]["kind"] == kind])
        report["validation"].append(split)
        print(f"Held out {scenario}: observed {split['observed']['accuracy']:.1%}, "
              f"counterfactual {split['counterfactual']['accuracy']:.1%}", flush=True)
    head, distribution = fit(encoded, rows, range(len(rows)))
    report["training_distribution"] = distribution
    checkpoint = {"feature_version": FEATURE_VERSION, "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
                  "max_length": MAX_LENGTH, "actions": list(ACTIONS),
                  **{key: value.tolist() for key, value in head.state_dict().items()}}
    save(args.output, checkpoint)
    report["training_seconds_including_encoding"] = time.monotonic() - start
    save(args.report, report)
    print(f"Saved DistilBERT decision checkpoint to {args.output}", flush=True)


if __name__ == "__main__":
    main()
