"""Deterministic ordering shared by the blind study and its live demonstration."""

import hashlib

SEED = "sol-semantic-blind-v1"


def key(text):
    return hashlib.sha256((SEED + text).encode()).hexdigest()


def ordered_tests(tests, grades):
    return sorted(tests, key=lambda test: (-grades[test], key("filter/" + test)))
