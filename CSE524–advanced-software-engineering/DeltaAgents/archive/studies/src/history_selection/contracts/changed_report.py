"""Audit changed expectations and the additional detection beyond shared requirements."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tarfile
from tempfile import NamedTemporaryFile

from changed import inventory
from report import METHODS, PUBLISHED, REPEATS, SIDES, selections, stable, write_csv
from run import campaign_inputs, load, save, sha


def load_group(archive, tag, key, plan):
    result = {}
    ids = {row["id"] for row in plan["candidates"]}
    for repeat in REPEATS:
        for side in SIDES:
            name = f"{key}/{repeat}/{side}.json.gz"
            with gzip.open(archive.extractfile(name), "rt") as stream:
                record = json.load(stream)
            if (record["revision"] != plan[side] or record["mutants"].keys() != ids
                    or record["side"] != side or record["case"] != plan["case"]):
                raise ValueError(f"Bad evidence {name}")
            result[side, repeat] = record
    menu = result["pre", "first"]["original"].keys()
    for r in result.values():
        if r["original"].keys() != menu or any(
            x.get("tests", {}).keys() != menu for x in r["mutants"].values() if "tests" in x):
            raise ValueError(f"Inconsistent contract names: {tag}/{key}")
    return result


def repeatable(runs, side, name, candidate=None):
    values = []
    for repeat in REPEATS:
        r = runs[side, repeat]
        entries = r["original"] if candidate is None else r["mutants"][candidate].get("tests", {})
        values.append(entries.get(name))
    return values[0] if stable(*values) else None


def pack_followup(work, target, inputs):
    attempts = [load(file) for file in sorted((work/"attempts").glob("*.json"))]
    if not attempts or any(a["inputs"] != inputs for a in attempts):
        raise ValueError("Missing or mismatched follow-up receipt")
    with NamedTemporaryFile(dir=target.parent, delete=False) as file:
        temp = Path(file.name)
    with tarfile.open(temp, "w:gz") as archive:
        for path in sorted(work.rglob("*")):
            if path.suffix in (".json", ".gz"):
                archive.add(path, arcname=path.relative_to(work))
    temp.replace(target)
    return attempts


def main():
    focus, inputs, work = inventory()
    groups, _, _ = campaign_inputs()
    baseline = PUBLISHED/"measurements.tar.gz"
    followup = PUBLISHED/"changed-measurements.tar.gz"
    if sha(baseline) != load(PUBLISHED/"provenance.json")["evidence_sha256"]:
        raise ValueError("Changed primary evidence")
    # Allow rescoring on a fresh machine using the two exported archives.
    if (work/"attempts").exists():
        attempts = pack_followup(work, followup, inputs)
    else:
        with tarfile.open(followup) as ar:
            attempts = [json.load(ar.extractfile(p)) for p in ar.getnames() if p.startswith("attempts/")]
        if not attempts or any(a["inputs"] != inputs for a in attempts):
            raise ValueError("Missing or mismatched archived follow-up receipt")
    menu_rows, candidates, per_commit = [], [], []
    examples = {}
    clocks = Counter()
    with tarfile.open(baseline) as base, tarfile.open(followup) as extra:
        for key, group in sorted(groups.items(), key=lambda it: int(it[1]["plan"]["case"])):
            plan = group["plan"]
            case = plan["case"]
            sets = {"first": load_group(base, "first", key, plan)}
            if key in focus:
                sets["followup"] = load_group(extra, "followup", key, plan)
                for r in sets["followup"].values():
                    clocks["candidate_builds"] += len(r["mutants"])
                    clocks["build_errors"] += sum("build_error" in m for m in r["mutants"].values())
                    clocks["original_calls"] += len(r["original"])
                    clocks["mutant_calls"] += sum(len(m.get("tests", {})) for m in r["mutants"].values())
            shared, changed = [], []
            for tag, runs in sets.items():
                for name in runs["pre", "first"]["original"]:
                    a, b = (repeatable(runs, side, name) for side in SIDES)
                    status = "unknown" if a is None or b is None else {
                        (True, True): "shared", (False, True): "newly_satisfied",
                        (True, False): "lost", (False, False): "neither"}[a["strong"], b["strong"]]
                    menu_rows.append({"case": case, "bank": tag, "test": name, "original_status": status})
                    if status == "shared":
                        shared.append((tag, name))
                    if status == "newly_satisfied":
                        changed.append((tag, name))
            by_arm = selections(group)
            for row in plan["candidates"]:
                ident = row["id"]
                c = {"case": case, "id": ident}
                # Shared tests from both applicable banks must all pass to call a detection unique.
                checks = [repeatable(sets[tag], "post", name, ident) for tag, name in shared]
                shared_result = ("fail" if any(x is not None and not x["strong"] for x in checks) else
                                 "unknown" if not checks or None in checks else "pass")
                c["shared_contracts"] = shared_result
                for tag, runs in sets.items():
                    hits = []
                    paired = {}
                    missing = False
                    domain = [name for bank, name in changed if bank == tag]
                    for name in domain:
                        obs = repeatable(runs, "post", name, ident)
                        if obs is None:
                            missing = True
                        elif not obs["strong"]:
                            hits.append(name)
                            parent = repeatable(runs, "pre", name, ident)
                            paired[name] = None if parent is None else parent["digest"] == obs["digest"]
                            if shared_result == "pass":
                                examples.setdefault((case, tag, ident), {"case": case, "bank": tag, "id": ident,
                                    "function": row["function"], "file": row["file"], "line": row["line"],
                                    "operator": [row["original"],row["replacement"]], "test": name,
                                    "parent_mutant": parent, "post_mutant": obs,
                                    "parent_original": repeatable(runs, "pre", name),
                                    "post_original": repeatable(runs, "post", name)})
                    c[tag] = ("not_applicable" if not domain else "fail" if hits else "unknown" if missing else "pass")
                    c[tag+"_hits"] = "|".join(hits)
                    c[tag+"_all_failure_signatures_match_parent_mutant"] = (
                        all(x is True for x in paired.values()) if paired else None)
                c.setdefault("followup", "not_applicable")
                c.setdefault("followup_hits", "")
                c.setdefault("followup_all_failure_signatures_match_parent_mutant", None)
                c["file"], c["line"] = row["file"], row["line"]
                c.update({method: ident in chosen for method, chosen in by_arm.items()})
                candidates.append(c)
            current = [c for c in candidates if c["case"] == case]
            for tag in sets:
                for method in ("all", *METHODS):
                    selected = [c for c in current if method == "all" or c[method]]
                    counts = Counter(c[tag] for c in selected)
                    hits = [c for c in selected if c[tag] == "fail"]
                    per_commit.append({"case": case, "bank": tag, "method": method,
                        "candidates": len(selected), "applicable": sum(counts[k] for k in ("pass", "fail", "unknown")),
                        "changed_contract_kills": len(hits), "post_unknown": counts["unknown"],
                        "unique_lines_killed": len({(c["file"], c["line"]) for c in hits}),
                        "unique_lines_shared_all_pass": len({(c["file"], c["line"]) for c in hits if c["shared_contracts"] == "pass"}),
                        "shared_all_pass_among_kills": sum(c["shared_contracts"] == "pass" for c in hits),
                        "shared_unknown_among_kills": sum(c["shared_contracts"] == "unknown" for c in hits),
                        "killed_by_both_banks": sum(c["first"] == c["followup"] == "fail" for c in selected)})
    save(PUBLISHED/"changed-provenance.json", {"inputs": inputs, "evidence_sha256": sha(followup),
         "report_sha256": sha(Path(__file__)), "attempts": attempts, **clocks})
    save(PUBLISHED/"changed-examples.json", list(examples.values()))
    write_csv(PUBLISHED/"contract-applicability.csv", menu_rows)
    write_csv(PUBLISHED/"changed-candidates.csv", candidates)
    write_csv(PUBLISHED/"changed-selectors.csv", per_commit)
    for row in per_commit:
        if row["applicable"] and row["method"] in ("all","parent_kill_count","full_pipeline"):
            print(row)


if __name__ == "__main__":
    main()
