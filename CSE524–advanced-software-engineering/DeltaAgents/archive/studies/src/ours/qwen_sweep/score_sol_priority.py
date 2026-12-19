"""Evaluate explicit Sol relevance boosts from cached replies, with no model calls."""
from collections import Counter

import numpy as np

from cohort_data import PROJECTS, save
from evaluate import metrics, stage_groups
from ours.llm_augmentation.semantics import MUTANT_FEATURES
from run_sol_sweep import RUN, cohorts
from score_sol_sweep import FIXED, fit_path, load, other_metrics, ranking_row

POLICY = "24"


def order(case, scores):
    return np.lexsort((case["ids"], case["distance"], -scores))


def priority(case, static_scores, sol_features):
    categories = MUTANT_FEATURES["change_intent_alignment"]
    alignment = sol_features[:, :len(categories)].argmax(axis=1)
    levels = dict(direct_violation=2, indirect_impact=1, no_evidence_of_impact=0, unknown=0)
    boost = np.array([levels[categories[i]] for i in alignment])
    # Ranking percentiles use the same tie handling as the saved evaluator.
    static_position = np.argsort(order(case, static_scores))
    span = max(1, len(static_position) - 1)
    # 1/2 for direct, 1/4 for indirect. Integer scaling preserves exact score ties.
    blended = 4 * (span - static_position) + span * boost
    return blended, boost, [categories[i] for i in alignment]


def run():
    cases = cohorts()
    data, matrix, _ = load(cases, [POLICY])
    report = {"protocol": {"source_radius": int(POLICY), "model": "gpt-6.2-sol", "effort": "low",
                           "base_ranker": FIXED, "direct_boost": 0.5, "indirect_boost": 0.25,
                           "other_boost": 0, "new_model_calls": 0,
                           "status": "Exploratory evaluation on previously viewed commits"},
              "stages": {}}
    for stage in ("development", "holdout"):
        results = {}
        positives = []
        role_counts = Counter()
        for earlier, targets in stage_groups(cases, stage):
            fit = {}
            for method, arm in (("static", ("static", "")), ("sol_xgb", ("full", POLICY))):
                fit[method] = fit_path(data, matrix[arm], earlier, targets, FIXED[:3],
                                       (FIXED[3:],))[FIXED[3:]][0]
            offset = 0
            for uid in targets:
                case = data[uid]
                end = offset + len(case["ids"])
                local_scores = {m: s[offset:end] for m, s in fit.items()}
                static_width = matrix["static", ""][uid].shape[1]
                sol_features = matrix["mutant", POLICY][uid][:, static_width:]
                blended, semantic, roles = priority(case, local_scores["static"], sol_features)
                local_scores.update(distance=-case["distance"], static_plus_sol=blended, sol_priority=semantic)
                ranks = {m: np.argsort(order(case, s)) + 1 for m, s in local_scores.items()}
                for method, scores in local_scores.items():
                    results.setdefault(method, []).append(ranking_row(case, scores))
                for i, label in enumerate(case["y"]):
                    role_counts[roles[i], int(label)] += 1
                    if label == 1:
                        positives.append(dict(post=uid, case=case["case"]["case"],
                                              project=case["case"]["project"], id=str(case["ids"][i]),
                                              sol_alignment=roles[i],
                                              ranks={m: int(r[i]) for m, r in ranks.items()}))
                offset = end
        report["stages"][stage] = dict(
            results={method: dict(total=metrics(rows), other_budgets=other_metrics(rows),
                                  by_project={p: metrics([r for r in rows if r["project"] == p])
                                              for p in PROJECTS}, cases=rows)
                     for method, rows in results.items()},
            confirmed_mutants=positives,
            alignment_counts=[dict(alignment=role, label=y, count=count)
                              for (role, y), count in sorted(role_counts.items())])
    save(RUN / "direct-priority-diagnostic.json", report)


if __name__ == "__main__":
    run()
