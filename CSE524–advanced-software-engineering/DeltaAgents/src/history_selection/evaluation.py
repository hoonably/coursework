"""Independent scoring on the complete paired candidate pool."""
import random
from statistics import mean
from selection import budget


def labels(pre, post):
    if pre["mutants"].keys() != post["mutants"].keys():
        raise ValueError("Different candidate populations")
    if pre["original"].keys() != post["original"].keys():
        raise ValueError("Different parent and current test inventories")
    tests = [t for t, outcome in pre["original"].items() if outcome is not None]
    if not tests:
        raise ValueError("No stable parent tests")
    result = {}
    for key, item in post["mutants"].items():
        uncertain = False
        witness = []
        for test in tests:
            orig, before, after = post["original"][test], pre["mutants"][key]["outcomes"].get(test), item["outcomes"].get(test)
            if None in (orig, before, after):
                uncertain = True
            elif after != before and after != orig:
                witness.append(test)
        result[key] = {"relevant": True if witness else None if uncertain else False,
                       "witnesses":witness}
    return result


def metrics(plan, truth, selected):
    n = len(selected)
    if n != len(set(selected)) or n != budget(len(truth)) or not set(selected) <= truth.keys():
        raise ValueError("Invalid selection or budget")
    good = {k for k,v in truth.items() if v["relevant"] is True}
    unknown = {k for k,v in truth.items() if v["relevant"] is None}
    hits = good.intersection(selected)
    u = len(unknown.intersection(selected))
    sites = {(r["file"],r["line"]) for r in plan["candidates"] if r["id"] in hits}
    denominator_hi = len(good)+len(unknown)-u
    denominator_lo = len(good)+u
    return {"budget":n, "hits":len(hits), "positive_sites":len(sites), "unknown_selected":u,
            "precision_lower":len(hits)/n, "precision_upper":(len(hits)+u)/n,
            "recall_confirmed":len(hits)/len(good) if good else None,
            "recall_lower":len(hits)/denominator_hi if denominator_hi else None,
            "recall_upper":(len(hits)+u)/denominator_lo if denominator_lo else None}


def averages(rows):
    return {key:mean(values) if (values := [r[key] for r in rows if r[key] is not None]) else None
            for key in rows[0]}


def evaluate(plan, pre, post, selections):
    truth = labels(pre,post)
    ids = sorted(truth)
    arms = {name:metrics(plan,truth,chosen) for name,chosen in selections.items()}
    draws = [random.Random(seed).sample(ids,budget(len(ids))) for seed in range(100)]
    arms["random_100"] = averages([metrics(plan,truth,draw) for draw in draws])
    return {"project":plan["project"],"case":plan["case"],"pre":plan["pre"],"post":plan["post"],
            "eligible":plan["eligible"],"pool":len(ids),"positives":sum(v["relevant"] is True for v in truth.values()),
            "unknown":sum(v["relevant"] is None for v in truth.values()),"tests":sum(v is not None for v in pre["original"].values()),
            "labels":truth,"arms":arms}


def summarize(rows):
    result = {}
    for arm in sorted({arm for row in rows for arm in row["arms"]}):
        subset = [row for row in rows if arm in row["arms"]]
        result[arm] = {"cases":len(subset), "cases_with_positive":sum(r["positives"]>0 for r in subset),
                       "macro":averages([r["arms"][arm] for r in subset])}
    comparisons = [("raw_history","no_history"),("grouped_history","no_history"),("grouped_history","raw_history"),
                   ("grouped_history","shuffled_groups"),("full_pipeline","plain_pipeline"),
                   ("full_pipeline","grouped_history")]
    for method,control in comparisons:
        delta = [r["arms"][method]["precision_lower"] - r["arms"][control]["precision_lower"]
                 for r in rows if method in r["arms"] and control in r["arms"]]
        if delta:
            rng = random.Random(314159)
            samples = sorted(mean(rng.choices(delta,k=len(delta))) for _ in range(2000))
            result[method+"_minus_"+control] = {
                "paired_commits":len(delta),"delta_confirmed_precision":mean(delta),
                "bootstrap_95":[samples[49],samples[1949]] if len(delta)>1 else None,
                "win_tie_loss":[sum(x>0 for x in delta),sum(x==0 for x in delta),sum(x<0 for x in delta)]}
    return result
