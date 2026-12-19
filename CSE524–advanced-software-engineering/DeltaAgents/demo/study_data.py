"""Public summaries of the archived 50-commit evaluation."""

import json
from math import isclose
from pathlib import Path
from statistics import mean


EVALUATION = Path(__file__).resolve().parents[1] / "docs" / "final-evaluation"

RANK_BUDGETS = (5, 10, 20, 50)
FILTER_METHODS = (
    ("kill_reach", "Parent kill/reach"),
    ("lexical", "Lexical overlap"),
    ("qwen8_code", "Qwen3-8B, source only"),
    ("hash_only", "Fixed test-ID hash"),
    ("uniform", "Uniform random (expected)"),
)


ARCHIVED = EVALUATION.parents[1] / "archive/studies/docs/final-evaluation"


def _read(relative_path, directory=EVALUATION):
    return json.loads((directory / relative_path).read_bytes())


def _macro_at20(rank_lists):
    return mean(sum(rank <= 20 for rank in ranks) / len(ranks)
                for ranks in rank_lists if ranks)


def _proposal(proposal, commits, confirmed, scheduled_pairs):
    protocol = proposal["protocol"]
    mutant_budget = protocol["budget"]
    assert len(protocol["cases"]) == commits
    assert sum(row["positives"] for row in protocol["cases"]) == confirmed
    variants = (
        ("code", "Code only"),
        ("raw", "Raw parent observations"),
        ("grouped", "Grouped parent observations"),
        ("rolling", "Grouped observations + rolling feedback"),
    )
    paths = (
        ("plain_pipeline", "Code only", "code"),
        ("full_pipeline", "History + feedback", "rolling"),
    )
    assert [key for key, _ in variants] == protocol["selection"]

    models = []
    for key, label in (("qwen8", "Qwen3-8B"), ("sol", "GPT-6.2 Sol (Low)")):
        data = proposal["models"][key]["all"]
        assert data["commits"] == commits
        ranks = data["ranks"]
        pipeline_paths = []
        for path_key, path_label, rank_key in paths:
            reruns = data["reruns"][path_key]
            cost = data["e2e"][path_key]
            assert reruns["scheduled"] == scheduled_pairs
            assert reruns["relevant_selected"] == ranks[rank_key]["hits"][str(mutant_budget)]
            assert isclose(cost["total_seconds"], sum(cost["stages"].values()))
            pipeline_paths.append({
                "id": path_key,
                "label": path_label,
                "found": reruns["relevant_observed"],
                "scheduled_pairs": reruns["scheduled"],
                "total_seconds": cost["total_seconds"],
                "median_seconds": cost["median_seconds"],
                "input_tokens": cost["usage"]["input_tokens"],
                "output_tokens": cost["usage"]["output_tokens"],
            })
        models.append({
            "id": key,
            "label": label,
            "rank_hits": [ranks[variant]["hits"][str(mutant_budget)] for variant, _ in variants],
            "paths": pipeline_paths,
        })
    return {
        "mutant_budget": mutant_budget,
        "test_percent": round(protocol["rerun_fraction"] * 100),
        "feedback_memory": protocol["memory"],
        "feedback_order": "Each project is processed in commit-date order. "
                          "Feedback uses the latest strictly earlier commits in that project.",
        "rank_variants": [{"id": key, "label": label} for key, label in variants],
        "models": models,
    }


def cohort():
    """Return the report's ranking and fixed-selection filter comparisons."""
    ranking = _read("all-methods.json", ARCHIVED)
    proposal = _read("proposal-50/results.json", ARCHIVED)
    parent = proposal["models"]["qwen8"]["all"]["ranks"]["parent_kill_count"]
    ensemble_results = _read("ensemble-verification/results.json")
    ensemble = ensemble_results["methods"]["ensemble"]["all"]
    sol = ranking["methods"]["sol"]["combined"]
    qwen = ranking["methods"]["qwen8"]["combined"]
    commits = ranking["commits"]
    confirmed = ranking["confirmed"]
    assert parent["positives"] == confirmed
    assert all(row["commits"] == commits and row["positives"] == confirmed
               for row in (ensemble, sol, qwen))

    positive_commits = sum(case["positives"] > 0 for case in proposal["protocol"]["cases"])
    rank_methods = [
        (
            "parent",
            "Parent kill count",
            [parent["hits"][str(k)] for k in RANK_BUDGETS],
            0.415,  # Rounded macro R@20 published in report/final/sections/05_results.tex.
        ),
        (
            "sol",
            "GPT-6.2 Sol (Low), direct",
            [round(sol["recall"][k] * confirmed) for k in RANK_BUDGETS],
            _macro_at20(row["positive_ranks"] for row in sol["rows"]),
        ),
        (
            "ensemble",
            "MuDelta-inspired static ensemble",
            [round(ensemble["recall"][k] * confirmed) for k in RANK_BUDGETS],
            _macro_at20(ensemble_results["ranks"]["ensemble"]),
        ),
        (
            "qwen8",
            "Qwen3-8B, direct",
            [round(qwen["recall"][k] * confirmed) for k in RANK_BUDGETS],
            _macro_at20(row["positive_ranks"] for row in qwen["rows"]),
        ),
    ]

    replay = _read("fixed-filter-50/budget-sensitivity.json", ARCHIVED)["budgets"]
    native = _read("fixed-filter-50/results.json", ARCHIVED)["all"]
    native_arms = native["arms"]
    reference = native_arms["kill_reach"]
    parent_rank_seconds = (reference["total_wall_seconds"] - reference["filter_wall_seconds"]
                           - reference["native_wall_seconds"])
    assert parent_rank_seconds >= 0 and all(
        isclose(arm["total_wall_seconds"],
                parent_rank_seconds + arm["filter_wall_seconds"] + arm["native_wall_seconds"])
        for arm in native_arms.values()
    )
    sol_timing = ranking["methods"]["sol"]["recorded_timing"]
    qwen_timing = ranking["methods"]["qwen8"]["recorded_timing"]
    rank_timing = {
        "parent_prepared_seconds": parent_rank_seconds,
        "sol_original_active_seconds": sol_timing["original"]["active_seconds"],
        "sol_additional_wall_seconds": sol_timing["additional"]["seconds"],
        "qwen_original_paired_batch_seconds": qwen_timing["original"]["batch_seconds_clean"],
        "qwen_original_mixed_batch_seconds": qwen_timing["original"]["batch_seconds_mixed"],
        "qwen_additional_batch_seconds": qwen_timing["additional_gpu_batch_seconds"],
    }
    selected_positives = parent["hits"]["20"]
    assert native["commits"] == commits
    assert native["selected"] == parent["candidates_reviewed"]
    assert [budget["percent"] for budget in replay] == [5, 10, 25]
    filter_budgets = []
    for budget in replay:
        percent = budget["percent"]
        row = budget["all"]
        assert row["commits"] == commits
        assert row["selected_positives"] == selected_positives
        results = {}
        for method, score in row["methods"].items():
            assert score["confirmed"] == score["reference_covered"]
            assert score["witness_pairs"] == score["reference_pairs"]
            result = {"found": score["confirmed"], "witness_pairs": score["witness_pairs"]}
            if percent == 25:
                observed = native_arms[method]
                assert observed["scheduled"] == row["scheduled_pairs"]
                assert observed["relevant_selected"] == selected_positives
                assert observed["relevant_observed"] == result["found"]
                assert observed["observed_witness_pairs"] == result["witness_pairs"]
                result["decision_seconds"] = observed["filter_wall_seconds"]
                result["total_seconds"] = observed["total_wall_seconds"]
            results[method] = result

        expected = row["uniform_expected"]
        if percent == 25:
            assert expected == native["uniform_expected"]
        results["uniform"] = {
            "found": expected["relevant_covered"],
            "witness_pairs": expected["witness_pairs_covered"],
        }
        filter_budgets.append({
            "percent": percent,
            "mode": "native" if percent == 25 else "replay",
            "scheduled_pairs": row["scheduled_pairs"],
            "methods": results,
        })

    return {
        "commits": commits,
        "candidates": ranking["candidates"],
        "confirmed": confirmed,
        "ranking": {
            "budgets": list(RANK_BUDGETS),
            "positive_commits": positive_commits,
            "timing": rank_timing,
            "methods": [{"id": key, "label": label, "hits": hits, "macro_at20": macro}
                        for key, label, hits, macro in rank_methods],
        },
        "filtering": {
            "selected_mutants": native["selected"],
            "selected_positives": selected_positives,
            "eligible_pairs": reference["possible"],
            "witness_pairs": reference["witness_pairs"],
            "methods": [{"id": key, "label": label, "expected": key == "uniform"}
                        for key, label in FILTER_METHODS],
            "budgets": filter_budgets,
        },
        "proposal": _proposal(proposal, commits, confirmed, reference["scheduled"]),
    }
