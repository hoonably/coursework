"""Compute per-mutant history vectors from parent test outcomes."""

def history_vectors(history):
    reference = history["original"]
    vectors = {}
    for key, row in history["mutants"].items():
        valid = {t for t, ref in reference.items() if ref is not None}
        outcomes = row["outcomes"]
        vectors[key] = {
            "killed":tuple(sorted(t for t in valid if outcomes.get(t) is not None and outcomes[t]!=reference[t])),
            "reached":tuple(sorted(valid.intersection(row.get("reached",[])))),
            "unknown":tuple(sorted(t for t in valid if outcomes.get(t) is None))}
    return vectors
