"""Build an evaluation-only oracle from two complete executions of every candidate."""
from acquire import read_stage
from cohort import load


def parent_reference(folder, pre):
    file = folder/"parent-label-recovery.json"
    if not file.exists():
        return pre, {"mutants":{}, "setup_seconds":0}
    raw = load(file)
    rows = dict(pre["mutants"])
    for key, value in raw["mutants"].items():
        if "error" not in rows[key]:
            raise ValueError("Oracle recovery replaced an available parent observation")
        if value["outcomes"]:
            rows[key] = value
    return {**pre, "mutants":rows}, raw


def agree(first, second, side):
    originals = first["original"]
    if originals.keys()!=second["original"].keys() or first["mutants"].keys()!=second["mutants"].keys():
        raise ValueError("Replication used different tests or mutants")
    stable = {k for k,v in originals.items() if v is not None and second["original"][k]==v}
    baseline = {k:v if k in stable else None for k,v in originals.items()}
    counts = {"different_known_pairs":0,"both_known_pairs":0,"unstable_originals":sum(
        v is not None and k not in stable for k,v in originals.items())}
    rows = {}
    for key,r in first["mutants"].items():
        a, b = r["outcomes"],second["mutants"][key]["outcomes"]
        outcomes = {}
        for test in stable:
            x,y = a.get(test),b.get(test)
            if x is not None and y is not None:
                counts["both_known_pairs"]+=1
                if x==y:
                    outcomes[test]=x
                else:
                    counts["different_known_pairs"]+=1
        rows[key] = {"outcomes":outcomes}
    # Keep the registered parent test set fixed. Loss of an eligible original
    # on repetition makes the corresponding mutant outcome unknown.
    return {"original":originals if side=="pre" else baseline,"mutants":rows},counts


def verified_reference(folder, plan, raw_pre, raw_post):
    repeat = {s:read_stage(folder/"repeat",plan,s) for s in ("pre","post")}
    pre, recover = parent_reference(folder,raw_pre)
    second_pre, repeat_recover = parent_reference(folder/"repeat",repeat["pre"])
    before, stats_pre = agree(pre,second_pre,"pre")
    after, stats_post = agree(raw_post,repeat["post"],"post")
    return before, after, pre, repeat, recover, repeat_recover, {"pre":stats_pre,"post":stats_post}
