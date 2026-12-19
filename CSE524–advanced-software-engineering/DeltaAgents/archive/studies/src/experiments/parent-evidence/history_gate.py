"""Use a mutant's observed parent kills to gate refinements to a shared file budget."""
import argparse
import math
from pathlib import Path

import qwen_hybrid as fusion
from blind_order import key
from cohort_data import read, save

full = fusion.full
study = fusion.study


def prepare(model, out):
    inventory = read(study.WORK / "inputs.json")
    archive = full.ev.read_gzip(study.REPORT / "model-grades.json.gz")
    file_answers = {r["key"]: r["answer"]["grades"] for r in archive[model]["rows"]}
    batches = read(full.OUT / "mapping.json")
    individual = {}
    for r in full.jsonl(full.model_paths(model)[0] / "answers.jsonl"):
        uid, mid, tests = batches[r["key"]]
        individual.setdefault((uid, mid), {}).update(zip(tests, map(int, r["answer"]["grades"]), strict=True))
    plans = {}
    for c in study.cases():
        uid = c["post"]
        info = inventory[uid]
        tests = info["tests"]
        cap = math.ceil(len(tests) / 4)
        case = Path(c["path"])
        sides = [full.parent_reference(case/d, read(case/d/"pre.json"))[0] for d in ("initial","repeat")]
        parent = full.agree(*sides, "pre")[0]
        plan = read(case/"plan.json")
        ir = full.matched.retrieval(plan, study.repo_for(c), tests, info["selected"])
        grades = {}
        for job, (file, ts) in info["jobs"].items():
            grades.setdefault(file, {}).update(zip(ts, map(int, file_answers[job]), strict=True))
        arms = {"shared_anchor": {}, "parent_gate": {}}
        for mid, file in info["selected"].items():
            f = fusion.midranks(grades[file])
            m = fusion.midranks(individual[uid,mid])
            # A test receives one vote per source; static lists contain only
            # top-budget items. The same file grade applies to every mutant.
            anchor = {t: f[t] for t in tests}
            for ranking in (info["lexical"][mid], ir[mid]):
                for i, t in enumerate(ranking):
                    anchor[t] += (cap-i)/cap
            ordered = sorted(tests, key=lambda t: (-anchor[t], key("filter/"+t)))
            shared = ordered[:cap]
            old = parent["mutants"][mid]["outcomes"]
            killed = {t for t in tests if old.get(t) is not None and old[t] != parent["original"][t]}
            # Preserve the high-confidence three quarters. A recorded parent
            # kill opens the remaining slots to individual judgement, within
            # the first two budgets of candidates supported by the shared rank.
            prefix = cap - math.ceil(cap/4)
            refined = shared
            if killed:
                fringe = ordered[prefix:2*cap]
                fringe.sort(key=lambda t: (-m[t], t not in killed, -anchor[t], key("filter/"+t)))
                refined = shared[:prefix] + fringe[:cap-prefix]
            for name, result in (("shared_anchor", shared), ("parent_gate", refined)):
                assert len(set(result)) == cap
                arms[name][mid] = result
        plans[uid] = arms
    for arm in arms:
        assert sum(len(ts) for row in plans.values() for ts in row[arm].values()) == 14038
    path = out/"schedules.json"
    if path.exists() and read(path) != plans:
        raise ValueError("Existing frozen schedule differs")
    save(path, plans)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("qwen8", "sol"))
    args = cli.parse_args()
    fusion.OUT = full.WORK / ("parent-gate-" + args.model)
    fusion.OUT.mkdir(exist_ok=True)
    prepare(args.model, fusion.OUT)
    fusion.run()
    fusion.score(result_stem=args.model+"-history-gate")
