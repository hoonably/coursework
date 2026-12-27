"""Identify commit-relevant mutants from confirmed outcomes."""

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
