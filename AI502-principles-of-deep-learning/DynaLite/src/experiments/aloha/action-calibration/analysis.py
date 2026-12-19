"""CliffStop Algorithm 1 and paired held-out summaries."""

from statistics import mean
from schedules import BY_BUDGET


def aggregate_round(hosts, expected_indices):
    count = hosts[0]["budget"]
    names = BY_BUDGET[count]
    rows = [row for host in hosts for row in host["rows"]]
    if (
        len(rows) != 20
        or {r["index"] for r in rows} != expected_indices
        or any(h["budget"] != count or tuple(h["names"]) != names or len(h["rows"]) != 10 for h in hosts)
    ):
        raise ValueError("Calibration inputs are incomplete or overlap")
    metrics = {}
    for i, n in enumerate(names):
        gaps = [d for r in rows for d in r["gaps"][i]]
        taus = [t for r in rows for t in r["tau"]]
        if len(gaps) != 80 or len(taus) != 80:
            raise ValueError("Expected 80 paired chunks")
        metrics[n] = dict(exceed=sum(d > t for d, t in zip(gaps, taus)), mean_mm=mean(gaps))
    best = min(names, key=lambda n: (metrics[n]["exceed"], metrics[n]["mean_mm"], n))
    return dict(
        budget=count, best=best, unit_count=80, **metrics[best], placements=len(names), metrics=metrics
    )


def decision(rounds):
    curr = rounds[-1]
    if len(rounds) > 1:
        prev = rounds[-2]
        if prev["exceed"] <= 8 and prev["exceed"] - curr["exceed"] <= 4:
            return dict(
                stop=True,
                selected=prev["best"],
                reason="paper_rule",
                selected_budget=prev["budget"],
                selected_exceed=prev["exceed"],
                lookahead_budget=curr["budget"],
                lookahead_exceed=curr["exceed"],
            )
    if curr["budget"] == 10:
        return dict(stop=True, selected="official", reason="no_shorter_qualifier", selected_budget=10)
    return dict(stop=False, next_budget=curr["budget"] + 1)


def summarize(rows):
    import numpy as np

    def stats(values):
        a = np.asarray(values, dtype=float)
        return dict(mean=float(np.mean(a)), p50=float(np.median(a)), p95=float(np.quantile(a, 0.95)))

    groups = {}
    for n in rows[0]["modes"]:
        rec = [r["modes"][n] for r in rows]
        t = {key: stats([r["timing"][key] for r in rec]) for key in rec[0]["timing"]}
        groups[n] = dict(
            calls=rec[0]["actual_calls"],
            candidate_mm=stats([g for r in rec for g in r["candidate_mm"]]),
            exceed_count=sum(sum(r["candidate_exceed"]) for r in rec),
            candidate_count=len(rows) * 4,
            winning_gap_mm=stats([r["winning_gap_mm"] for r in rec]),
            same_winner=sum(
                r["winner"] == scene["modes"]["official"]["winner"] for r, scene in zip(rec, rows)
            ),
            timing=t,
        )
    for n, r in groups.items():
        for label, key in (
            ("action_speedup", "action_wall_seconds"),
            ("decision_speedup", "decision_seconds"),
        ):
            r[label] = groups["official"]["timing"][key]["p50"] / r["timing"][key]["p50"]
    return dict(scenes=len(rows), modes=groups)
