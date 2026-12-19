"""Stable witness coverage of uniform test-selection controls on the frozen cohort."""
from math import ceil, comb, fsum
from random import Random

CUT = "7380cf792aa35b9328519c5f374036d5260704cb"


def uniform_expected(labels, eligible, selected, budget=None):
    """Calculate expected coverage from a uniform subset without replacement."""
    total = len(eligible)
    if budget is None:
        budget = ceil(total / 4)
    if not 0 <= budget <= total:
        raise ValueError("Uniform test budget must fit the eligible inventory")
    subsets = comb(total, budget)
    discoveries = []
    pairs = []
    for mutant in selected:
        witnesses = len(eligible.intersection(labels[mutant]["witnesses"]))
        discoveries.append((subsets - comb(total - witnesses, budget)) / subsets)
        pairs.append(budget * witnesses / total if total else 0.0)
    return {"relevant_covered": fsum(discoveries), "witness_pairs_covered": fsum(pairs)}


def sum_expected(values):
    rows = list(values)
    return {field: fsum(row[field] for row in rows) for field in rows[0]}


def neutral_order_ranges(populations, percentages, trials=100_000, seed=20261130):
    """Vary one change-blind test-ID order shared by all mutants and commits."""
    percentages = tuple(percentages)
    if trials < 1 or not percentages or any(not 1 <= pct <= 100 for pct in percentages):
        raise ValueError("Supply at least one trial and budgets from 1 to 100 percent")
    # Commits without a selected positive cannot change the coverage distribution.
    informative = [(tests, witnesses) for tests, witnesses in populations if witnesses]
    all_ids = sorted({t for tests, _ in informative for t in tests})
    index = {t: i for i, t in enumerate(all_ids)}
    cases = []
    for tests, witnesses in informative:
        eligible = [index[t] for t in tests]
        cutoffs = [(len(tests) * pct + 99) // 100 - 1 for pct in percentages]
        witness_ids = [[index[t] for t in group if t in tests] for group in witnesses]
        if any(not group for group in witness_ids):
            raise ValueError("A selected positive has no eligible witness")
        cases.append((eligible, cutoffs, witness_ids))

    rng = Random(seed)
    samples = {pct: [] for pct in percentages}
    for _ in range(trials):
        # One random key per ID preserves dependence for shared tests, even
        # across commits. The three budgets use prefixes of the same order.
        keys = [rng.random() for _ in all_ids]
        totals = dict.fromkeys(percentages, 0)
        for eligible, cutoffs, witnesses in cases:
            ordered_keys = sorted(keys[i] for i in eligible)
            first_witness = [min(keys[i] for i in group) for group in witnesses]
            for pct, cutoff in zip(percentages, cutoffs, strict=True):
                totals[pct] += sum(first <= ordered_keys[cutoff] for first in first_witness)
        for pct in percentages:
            samples[pct].append(totals[pct])

    percentiles = [10, 50, 90]
    coverage = {}
    for pct, values in samples.items():
        values.sort()
        coverage[str(pct)] = [values[(trials * q + 99) // 100 - 1] for q in percentiles]
    return {"trials": trials, "seed": seed, "percentiles": percentiles, "reference_coverage": coverage}
