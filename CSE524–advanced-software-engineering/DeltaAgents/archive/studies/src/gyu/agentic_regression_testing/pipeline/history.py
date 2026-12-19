"""Observed results, inference provenance and cross-revision retrieval."""

from dataclasses import dataclass, field


@dataclass
class Pair:
    revision: str
    mutant: tuple
    test: str
    decision: str
    reason: str
    source: str = "baseline"
    actual: str | None = None
    reused: str | None = None
    predicted: dict | None = None
    inferred: str | None = None
    origin: str | None = None
    seconds: float = 0.0
    entered_single: int | None = None
    rip: dict = field(default_factory=dict)
    feedback: dict = field(default_factory=dict)
    error: str = ""

    @property
    def outcome(self):
        return self.actual or self.reused or self.inferred

    @property
    def confirmed_kill(self):
        return self.actual == "K" or self.reused == "K"


class History:
    def __init__(self):
        self.revisions = {}
        self.rows = []

    def add(self, commit, rows):
        self.revisions[commit] = {(row.mutant, row.test): row for row in rows}
        self.rows.extend(rows)

    def precedent(self, old, mutant, test):
        if old is None:
            return None
        return self.revisions.get(old.commit, {}).get((mutant.identity, test))

    def similar(self, revision, mutant, test):
        candidates = []
        for row in reversed(self.rows):
            if row.actual is None or row.revision == revision.commit:
                continue
            same_mutation = row.mutant == mutant.identity
            same_node = row.mutant[:2] == mutant.identity[:2]
            same_operator = row.mutant[2] == mutant.operator
            same_test = row.test == test
            score = 5 * same_mutation + 2 * same_node + same_test + 0.5 * same_operator
            if score and (same_node or same_test or same_operator):
                candidates.append((score, row))
        candidates.sort(key=lambda item: -item[0])
        return [(score / 8.5, row) for score, row in candidates[:4]]

    def confidence_floor(self, configured):
        audits = [row for row in self.rows if row.predicted and row.actual and row.rip.get("prediction_audited")]
        if any(row.predicted["result"] != row.actual for row in audits[-12:]):
            return min(1.0, configured + 0.05)
        return configured
