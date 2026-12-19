"""Fixed group packets and retrieval ordering used by Table 2."""

import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import study
import group_baseline as proposal
from blind_order import ordered_tests
from cohort import load as read
from filtering import test_context
from selection import history_vectors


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
