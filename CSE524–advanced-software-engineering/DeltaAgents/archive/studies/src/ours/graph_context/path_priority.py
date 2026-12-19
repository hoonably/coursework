"""Score the registered, single graph-path-availability rule. Python standard library only."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets/cohort-50"
REPORT = ROOT / "docs/final-evaluation/graph-50"
sys.path.insert(0, str(ROOT / "src/ours/qwen_sweep"))
import history_prompt_report as scorer

HAS_PATH = {"dependency_or_call", "control_flow", "same_compiled_location"}
NO_PATH = {"no_path_within_12", "no_mapped_edit", "unmapped_site"}


def rank(cases, plans, graphs):
    orders = {}
    count = 0
    for case in cases:
        post = case["post"]
        candidates = plans[post]
        distance = sorted(candidates, key=lambda uid: (candidates[uid], uid))
        if len(distance) != case["size"] or set(distance) != set(graphs[post]):
            raise ValueError("Different candidate universe for " + post)
        available = set()
        for uid in distance:
            sides = graphs[post][uid]
            if set(sides) != {"pre", "post"} or any(s["status"] not in HAS_PATH | NO_PATH for s in sides.values()):
                raise ValueError("Unexpected evidence status for " + uid)
            if any(s["status"] in HAS_PATH for s in sides.values()):
                available.add(uid)
        orders[post] = [distance, sorted(distance, key=lambda uid: uid not in available)]
        count += len(available)
    return orders, count


def costs(output, times):
    rebuild = json.loads((REPORT / "coverage-rebuild.json").read_bytes())
    compilation = sum(r["wall_seconds"] for r in rebuild["stages"].values())
    lines = [f"Original-program graph rebuild (100 graphs, four workers per stage) took {compilation:.3f} s.",
             f"Reading frozen distance plans and decompressing the published path evidence took {times[0]:.3f} s.",
             f"Constructing both candidate orders across the 50 commits took {times[1]:.4f} s.",
             "No model calls, tokens, or native mutant tests. Ranking time excludes offline scoring."]
    print(output)
    print("\n### Observed CPU cost\n")
    print("\n".join("- " + v for v in lines))


def main():
    start = perf_counter()
    meta = json.loads((DATA / "manifest.json").read_bytes())
    cases = meta["cases"]
    graphs = json.loads(gzip.decompress((REPORT / "graph-evidence.json.gz").read_bytes()))
    if set(graphs) != {c["post"] for c in cases}:
        raise ValueError("Frozen graph case identities differ")
    archive = DATA / meta["archive"]["path"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != meta["archive"]["sha256"]:
        raise ValueError("Frozen observation/plan archive checksum differs")
    plans = {}
    with tarfile.open(archive) as tar:
        for c in cases:
            plan = json.load(tar.extractfile(c["path"] + "/plan.json"))
            plans[c["post"]] = {r["id"]:r["distance"] for r in plan["candidates"]}
    loaded = perf_counter()
    orders, count = rank(cases, plans, graphs)
    ranked = perf_counter()
    if len(orders) != 50 or sum(len(v[0]) for v in orders.values()) != 4007:
        raise ValueError("Incomplete cohort")
    # The complete rankings are fixed before target labels are opened.
    truth = scorer.study.truth_ids()
    per_method = []
    for i in range(2):
        method = {}
        for post, pair in orders.items():
            positions = [pos for pos,uid in enumerate(pair[i],1) if uid in truth[post]]
            method[post] = scorer.case_scores(positions,len(pair[i]))
        per_method.append(method)
    published = json.loads((REPORT/"model-results.json").read_bytes())["per_commit"]
    if any(row != published[uid]["methods"]["distance"] for uid,row in per_method[0].items()):
        raise ValueError("Distance scores differ from published study")
    exclusions = [
        ("All 50",set()),
        ("Exclude Cli-38",{("commons-cli-expansion","Cli-38")}),
        ("Exclude Coreutils 12",{("coreutils-18","12")}),
        ("Exclude both",{("commons-cli-expansion","Cli-38"),("coreutils-18","12")}),
    ]
    rows = ["| Cohort | Ranking | Positive commits | Mean macro R@1–20 | R@5 | R@10 | R@20 | R@50 | W/T/L |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope,omit in exclusions:
        subset = [c["post"] for c in cases if (c["project"], c["case"]) not in omit]
        if len(cases)-len(subset) != len(omit):
            raise ValueError("Named exclusion not found")
        ref, rule = [{u:method[u] for u in subset} for method in per_method]
        delta = scorer.paired(ref,rule)
        for method, data in [("Distance",ref),("Path first",rule)]:
            score = scorer.aggregate(list(data.values()))
            hits = dict(score["hits"])
            hits["50"] = sum(p <= 50 for v in data.values() for p in v["positive_ranks"])
            pos = score["positives"]
            recalls = [f"{hits[str(k)]}/{pos} ({hits[str(k)]/pos:.1%})" for k in (5,10,20,50)]
            paired = "—" if method=="Distance" else "/".join(str(delta[k]) for k in ("win","tie","loss"))
            rows.append("| "+" | ".join([scope,method,str(score["positive_commits"]),f"{score['macro_aur20']:.2%}",*recalls,paired])+" |")
    print(f"{count:,}/4,007 candidates enter the first group. All candidates receive a rank.\n")
    for c in cases:
        if (c["project"], c["case"]) not in {("commons-cli-expansion","Cli-38"),("coreutils-18","12")}:
            continue
        post = c["post"]
        positions = [{uid:i for i,uid in enumerate(a,1) if uid in truth[post]} for a in orders[post]]
        crossing = sorted((positions[0][uid], positions[1][uid]) for uid in truth[post]
                          if (positions[0][uid] <= 20) != (positions[1][uid] <= 20))
        if c["case"] == "Cli-38":
            print(f"Cli-38 positive rank: {sorted(positions[0].values())} -> {sorted(positions[1].values())}.")
        else:
            print(f"Coreutils 12 confirmed sites crossing K=20: {crossing}.")
    costs("\n".join(rows),(loaded-start,ranked-loaded))


if __name__ == "__main__":
    main()
