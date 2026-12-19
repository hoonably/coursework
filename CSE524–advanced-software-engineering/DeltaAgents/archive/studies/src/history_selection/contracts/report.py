"""Validate both native repetitions and rescore fixed selectors against contracts."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

from run import CASES, HERE, campaign_inputs, load, save, sha

PUBLISHED = HERE.parent / "results/functional-contracts"
HOLDOUT = HERE.parent / "results/coreutils-holdout"
METHODS = ("parent_kill_count", "full_pipeline", "no_history", "distance")
REPEATS = ("first", "second")
SIDES = ("pre", "post")


def write_csv(path, rows, fields=None):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stable(a, b):
    return bool(a and b and "digest" in a and a["digest"] == b.get("digest"))


def label(witnesses, incomplete):
    if witnesses:
        return "yes"
    return "unknown" if incomplete else "no"


def selections(group):
    return {"parent_kill_count": group["static"]["selections"]["parent_kill_count"],
            "distance": group["static"]["selections"]["distance"],
            "no_history": group["model"]["selections"]["no_history"], "full_pipeline": group["online"]["selected"]}


def evaluate(group, work, holdout):
    plan = group["plan"]
    key = plan["post"][:12]
    raw = {}
    rows = plan["candidates"]
    ids = {row["id"] for row in rows}
    timing = []
    for side in SIDES:
        for repeat in REPEATS:
            with gzip.open(work/key/repeat/(side+".json.gz"), "rt") as stream:
                record = json.load(stream)
            if (record["revision"] != plan[side] or record["side"] != side or record["case"] != plan["case"]
                    or record["mutants"].keys() != ids or len(ids) != plan["eligible"]):
                raise ValueError(f"Revision or candidate inventory mismatch: {key}, {side}, {repeat}")
            raw[side, repeat] = record
            mutants = list(record["mutants"].values())
            ntests = len(record["original"])
            for mutant in mutants:
                if "tests" in mutant and mutant["tests"].keys() != record["original"].keys():
                    raise ValueError("Incomplete test menu")
            timing.append({"case": plan["case"], "side": side, "repeat": repeat,
                           "builds": len(mutants), "build_errors": sum("build_error" in m for m in mutants),
                           "original_calls": ntests, "mutant_calls": sum(len(m.get("tests", {})) for m in mutants),
                           "setup_seconds": record["setup_seconds"], "job_seconds": record["seconds"]})

    menu = raw["pre", "first"]["original"].keys()
    if any(record["original"].keys() != menu for record in raw.values()):
        raise ValueError("Original test inventories differ")
    good = []
    for t in sorted(menu):
        if all(stable(a := raw[side,"first"]["original"][t], raw[side,"second"]["original"][t])
               and a["strong"] for side in SIDES):
            good.append(t)

    arms = selections(group)
    if any(len(chosen) != len(set(chosen)) or not set(chosen).issubset(ids) for chosen in arms.values()):
        raise ValueError("Invalid selected IDs")
    if len({len(chosen) for chosen in arms.values()}) != 1:
        raise ValueError("Unequal per-commit selection budget")
    summary = {"case": plan["case"], "post": plan["post"], "candidates": len(ids),
               "contract_cases": len(menu), "valid_contracts": len(good), "excluded": "|".join(sorted(set(menu)-set(good)))}
    candidates, examples = [], []
    for row in rows:
        k = row["id"]
        witnesses = defaultdict(list)
        missing = not good
        for t in good:
            pair = {}
            for side in SIDES:
                a, b = (raw[side,r]["mutants"][k].get("tests", {}).get(t) for r in REPEATS)
                if stable(a, b):
                    pair[side] = a
            if "post" in pair and not pair["post"]["strong"]:
                witnesses["post_fails"].append(t)
            if len(pair) != 2:
                missing = True
                continue
            parent, current = pair["pre"], pair["post"]
            if not parent["strong"] and not current["strong"]:
                witnesses["both_fail"].append(t)
            if parent["weak"] and not current["weak"]:
                witnesses["weak"].append(t)
            if parent["strong"] and not current["strong"]:
                witnesses["strong"].append(t)
                if current["weak"]:
                    witnesses["wrong_result"].append(t)
                examples.append({"case": plan["case"], "id": k, "test": t, "file": row["file"], "line": row["line"],
                                 "function": row["function"], "operator": row["original"]+" to "+row["replacement"],
                                 "parent": parent, "post": current})
        c = {"case": plan["case"], "id": k, "weak": label(witnesses["weak"], missing),
             "strong": label(witnesses["strong"], missing), "post_failure_observed": bool(witnesses["post_fails"]),
             "both_failure_observed": bool(witnesses["both_fail"]), "same_expected_exit_new_failure": bool(witnesses["wrong_result"]),
             "old_witness": group["evaluation"]["labels"][k]["relevant"],
             "holdout_witness": holdout[key][k]["relevant"], "strong_tests": "|".join(witnesses["strong"])}
        c.update({method: k in selected for method, selected in arms.items()})
        candidates.append(c)
    for mode in ("weak", "strong"):
        for status in ("yes", "no", "unknown"):
            summary[mode+"_"+status] = sum(c[mode] == status for c in candidates)
    summary["same_expected_exit"] = sum(c["same_expected_exit_new_failure"] for c in candidates)
    return summary, candidates, examples, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PUBLISHED)
    parser.add_argument("--archive", type=Path, help="Rescore an exported evidence archive instead of a native run")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    groups, inputs, work = campaign_inputs()
    with TemporaryDirectory() as tmp:
        if args.archive:
            work = Path(tmp)
            with tarfile.open(args.archive) as archive:
                archive.extractall(work, filter="data")
        holdout_file = HOLDOUT/"measurements.tar.gz"
        if sha(holdout_file) != load(HOLDOUT/"provenance.json")["evidence_sha256"]:
            raise ValueError("Independent workload archive mismatch")
        with tarfile.open(holdout_file) as archive:
            holdout = json.load(archive.extractfile("witnesses.json"))
        attempts = [load(file) for file in sorted((work/"attempts").glob("*.json"))]
        if not attempts or any(a["inputs"] != inputs for a in attempts):
            raise ValueError("Missing or mismatched campaign receipt")
        results, candidates, examples, timing = [], [], [], []
        for group in sorted(groups.values(), key=lambda g: int(g["plan"]["case"])):
            summary, labels, new_examples, clocks = evaluate(group, work, holdout)
            results.append(summary)
            candidates.extend(labels)
            examples.extend(new_examples)
            timing.extend(clocks)
        if len(timing) != 72 or sum(t["builds"] for t in timing) != 11060:
            raise ValueError("Incomplete native campaign")
        subsets = {"all": candidates}
        subsets.update({method: [c for c in candidates if c[method]] for method in METHODS})
        scores = []
        for name, subset in subsets.items():
            if name != "all" and len(subset) != 168:
                raise ValueError(f"Invalid total budget: {name}")
            hits = [c for c in subset if c["strong"] == "yes"]
            scores.append({"method": name, "candidates": len(subset),
                           "new_weak_failures": sum(c["weak"] == "yes" for c in subset),
                           "new_strong_failures": len(hits), "strong_hit_commits": len({c["case"] for c in hits}),
                           "strong_unknown": sum(c["strong"] == "unknown" for c in subset),
                           "any_post_failure": sum(c["post_failure_observed"] for c in subset),
                           "both_fail_same_test": sum(c["both_failure_observed"] for c in subset),
                           "new_strong_failure_with_expected_exit": sum(c["same_expected_exit_new_failure"] for c in subset),
                           "old_witness_among_strong": sum(c["old_witness"] is True for c in hits),
                           "holdout_witness_among_strong": sum(c["holdout_witness"] is True for c in hits)})
        published_archive = out/"measurements.tar.gz"
        if not args.archive:
            with NamedTemporaryFile(dir=out, delete=False) as file:
                temp = Path(file.name)
            with tarfile.open(temp, "w:gz", compresslevel=4) as archive:
                for file in sorted(work.rglob("*")):
                    if file.is_file() and file.suffix in (".json", ".gz"):
                        archive.add(file, arcname=file.relative_to(work))
            temp.replace(published_archive)
        write_csv(out/"commits.csv", results)
        write_csv(out/"candidates.csv", candidates)
        write_csv(out/"selectors.csv", scores)
        write_csv(out/"timing.csv", timing)
        if examples:
            save(out/"examples.json", examples)
        else:
            (out/"examples.json").unlink(missing_ok=True)
        save(out/"provenance.json", {"inputs": inputs, "report_sha256": sha(Path(__file__)),
                                     "holdout_archive_sha256": sha(holdout_file),
                                     "evidence_sha256": sha(args.archive or published_archive), "attempts": attempts,
                                     "distinct_command_contracts": sum(map(len, CASES.values())),
                                     "tests_across_commits": sum(s["contract_cases"] for s in results),
                                     "eligible_tests_across_commits": sum(s["valid_contracts"] for s in results),
                                     "mutant_calls": sum(t["mutant_calls"] for t in timing),
                                     "original_calls": sum(t["original_calls"] for t in timing),
                                     "build_errors": sum(t["build_errors"] for t in timing)})
        print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
