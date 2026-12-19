"""Retrospective controls for the one-test-per-commit evaluation."""
import json
import math
import re
from time import monotonic

from pick_test import CASES, HERE, OUT, SYSTEM, Model, sha, save
from run import load

PATTERN = re.compile(r"(?<![a-zA-Z0-9_-])(--[a-zA-Z][a-zA-Z0-9-]*|-[a-zA-Z])(?![a-zA-Z0-9_-])")


def main():
    start = monotonic()
    receipt = load(OUT/"test-choices.json")
    model = Model("cuda:0", 2)
    cards = {program+"/"+row["name"]: {"command": program, **row}
             for program, rows in CASES.items() for row in rows}
    names = sorted(cards)
    # A card in the absence of a change is identical at every occurrence.
    prompts = [json.dumps({"commit_message": "", "production_diff": "", "test": cards[name]}, sort_keys=True)
               for name in names]
    values, cost = model.scores(prompts, SYSTEM)
    margins = dict(zip(names, values, strict=True))
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Invalid no-context scores")
    controls = []
    for row in receipt["choices"]:
        menu = row["test_menu"]
        mentioned = set(PATTERN.findall(row["context"]["commit_message"]+"\n"+row["context"]["production_diff"]))
        options = {n: {arg for arg in cards[n]["argv"] if PATTERN.fullmatch(arg)} for n in menu}
        unique = {arg for args in options.values() for arg in args if sum(arg in opt for opt in options.values()) == 1}
        def flag_score(name):
            subset = mentioned & options[name] & unique
            return (len([x for x in subset if x.startswith("--")]), len(subset), row["lexical_scores"][name])
        scores = {name: flag_score(name) for name in menu}
        ordered = sorted(menu, key=lambda n: tuple(-x for x in scores[n])+(n,))
        controls.append({"case": row["case"], "literal_flag": ordered[0], "flag_scores": scores,
                         "no_patch_model": min(menu, key=lambda n: (-margins[n], n))})
    save(OUT/"test-choice-controls.json", {"source_sha256": sha(HERE/"control_test.py"),
         "original_choices_sha256": sha(OUT/"test-choices.json"), "no_patch_margins": margins,
         "cost": cost, "total_seconds": monotonic()-start, "choices": controls})


if __name__ == "__main__":
    main()
