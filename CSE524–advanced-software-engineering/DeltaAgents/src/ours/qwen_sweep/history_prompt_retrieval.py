"""Look up analogous mutant sites in the archived Qwen policy's earlier reruns."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path


CACHE = Path(__file__).resolve().parents[3] / ".local/datasets/mutation-selection"
POLICY = CACHE / "proposal-50-v1/qwen8"
WINDOW = 3


def _read(path):
    with path.open() as stream:
        return json.load(stream)


def _directory(case):
    path = Path(case["path"])
    return path if path.is_absolute() else CACHE / "portable-50" / path


@lru_cache(maxsize=64)
def _sites(directory, project, post):
    plan = _read(directory / "plan.json")
    if (plan["project"], plan["post"]) != (project, post):
        raise ValueError(f"Source plan identity differs for {post}")
    sites = {}
    for row in plan["candidates"]:
        # Reverse edit directions share an operator family (e.g. ==/!=).
        family = tuple(sorted((row["original"], row["replacement"])))
        if row["id"] in sites:
            raise ValueError(f"Duplicate site in {post}")
        sites[row["id"]] = row["file"], row["function"], family
    return sites


def _earlier(case, cases):
    earlier = [c for c in cases if c["project"] == case["project"]
               and c["post"] != case["post"] and int(c["date"]) < int(case["date"])]
    if len({c["post"] for c in earlier}) != len(earlier):
        raise ValueError("Duplicate historical commit")
    return sorted(earlier, key=lambda c: (int(c["date"]), c["post"]))[-WINDOW:]


@lru_cache(maxsize=64)
def _observations(directory, project, post):
    sites = _sites(directory, project, post)
    parent_path = directory / "initial/pre.json"
    if not parent_path.is_file():
        parent_path = CACHE / "history-selection" / project / post[:12] / "pre.json"
    parent = _read(parent_path)["mutants"]
    receipt = _read(POLICY / project / "native" / f"{post}.json")
    run = receipt["runs"]["full_pipeline"]
    if run["tests"] != receipt["decisions"]["full_pipeline"] or set(run["tests"]) != set(run["mutants"]):
        raise ValueError(f"Frozen test selections disagree with the rerun for {post}")
    result = []
    for ident, row in sorted(run["mutants"].items()):
        if set(row["outcomes"]) - set(run["tests"][ident]):
            raise ValueError(f"Found an unplanned test in the rerun for {post}/{ident}")
        comparable = witnesses = 0
        for test, new_mutant in row["outcomes"].items():
            old_mutant = parent[ident]["outcomes"].get(test)
            new_original = run["original"].get(test)
            if None in (new_mutant, old_mutant, new_original):
                continue
            comparable += 1
            witnesses += new_mutant != old_mutant and new_mutant != new_original
        result.append((ident, sites[ident], comparable, witnesses))
    # The historical model's completed receipt records witness-pair support
    # from these exact executions. This checks reconstruction independently.
    recorded = _read(POLICY / project / "completed" / f"{post}.json")["memory"]
    if (recorded["post"], recorded["observed_mutants"], recorded["witness_pairs"]) != (
        post, len(result), sum(row[3] for row in result)
    ):
        raise ValueError(f"Reconstructed observations differ from the archived feedback for {post}")
    return result


def _history(case, cases):
    return [(c, _observations(_directory(c), c["project"], c["post"])) for c in _earlier(case, cases)]


def case_memory(case, ordered_all_cases):
    """Return compact prompt fields keyed by the target's original candidate ID."""
    target = _sites(_directory(case), case["project"], case["post"])
    history = [row for _, rows in _history(case, ordered_all_cases) for row in rows]
    result = {}
    for ident, (file, function, family) in target.items():
        matches = [row for row in history if row[1][2] == family]
        same_file = [row for row in matches if row[1][0] == file]
        same_function = [row for row in same_file if row[1][1] == function]
        if same_function:
            match, rows = "function+operator", same_function
        elif same_file:
            match, rows = "file+operator", same_file
        else:
            match, rows = ("operator" if matches else "none"), matches
        result[ident] = dict(match=match, past_sites=len(rows),
                             sites_with_comparable_tests=sum(r[2] > 0 for r in rows),
                             sites_with_witness=sum(r[3] > 0 for r in rows))
    return result


def memory_provenance(case, ordered_all_cases):
    """Identify and fingerprint the policy observations used without sending IDs to the model."""
    commits = []
    for prior, rows in _history(case, ordered_all_cases):
        digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        commits.append(dict(post=prior["post"], date=int(prior["date"]), rerun_sites=len(rows),
                            comparable_pairs=sum(r[2] for r in rows), witness_pairs=sum(r[3] for r in rows),
                            observations_sha256=digest))
    return dict(policy="proposal-50-v1/qwen8/full_pipeline", project=case["project"],
                target=case["post"], target_date=int(case["date"]), prior_commits=commits)
