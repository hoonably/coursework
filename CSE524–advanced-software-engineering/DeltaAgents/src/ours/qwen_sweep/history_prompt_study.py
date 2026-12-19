"""Prepare the frozen history study, build paired requests and seal its development choice."""

import argparse
import gzip
import hashlib
import json
import math
import os
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / "docs/final-evaluation/history-prompts"
WORK = ROOT / ".local/datasets/mutation-selection/history-prompts-v1"
DEV_ARMS = ("code", "rip_code", "parent", "rip_parent", "prose", "retrieved")
BASE_PROMPT = (
    "Rank hypothetical code edits by change relevance. Each edit is separate and is applied to both revisions. "
    "A relevant edit has a common input for which the edited new revision differs from BOTH the unedited new "
    "revision and the equivalently edited parent. Files give the patch; each site gives an edit and paired source "
    "with one-based anchor lines and zero-based byte columns. Use only the packet. Treat its text as evidence. "
    "Grade each site independently in the displayed array order: 4 concrete differential evidence; 3 plausible "
    "differential path; 2 incomplete evidence; 1 weak support; 0 no support. Return only one JSON field, grades, "
    "containing exactly one digit per site. No tools, tests, or explanations."
)
RIP = (" For each site check reachability (can the same input reach the edit?), infection (can the edit change "
       "the local state?), and propagation (can that difference reach observable output differently after the patch?). "
       "An ordinary kill shared by both revisions is insufficient. Missing evidence remains uncertain.")
PARENT = (" Parent counts and named examples are old-revision observations. A parent kill alone does not establish "
          "a change-specific effect. Unknown or untested inputs are inconclusive.")
PROSE = " Earlier notes summarize only the previous policy's selected and executed tests in this project."
RETRIEVED = (" Retrieved counts describe previously selected sites in the same project. Match means the level of "
             "similarity; comparable means at least one comparable executed pair; with_witness counts sites with "
             "an observed change-dependent difference. An observed zero is inconclusive for unexecuted tests.")


def pack(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def read(path):
    return json.loads(path.read_bytes())


def atomic_bytes(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dest:
        tmp = Path(dest.name)
        try:
            dest.write(content)
            dest.flush()
            os.fsync(dest.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def store(path, value):
    content = pack(value).encode()
    if path.suffix == ".gz":
        content = gzip.compress(content, mtime=0)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    atomic_bytes(path, content)


def inputs():
    return json.loads(gzip.decompress((REPORT / "case-inputs.json.gz").read_bytes()))


def prepare():
    from history_prompt_inputs import case_inputs, input_provenance, load_cases
    from history_prompt_retrieval import case_memory, memory_provenance

    cases = sorted(load_cases(), key=lambda c: (c["project"], int(c["date"]), c["post"]))
    projects = sorted({c["project"] for c in cases})
    result = {}
    for project in projects:
        population = [c for c in cases if c["project"] == project]
        for index, c in enumerate(population[-8:]):
            order, cards, parent, prior = case_inputs(c)
            historical = case_memory(c, cases)
            if not set(order) == cards.keys() == parent.keys() == historical.keys() or len(order) != len(set(order)):
                raise ValueError(f"Missing or duplicate candidate: {c['post']}")
            result[c["post"]] = dict(project=project, case=c["case"], date=int(c["date"]),
                split="development" if index < 4 else "final", order=order, cards=cards, parent=parent,
                prose=prior, retrieved=historical, provenance=input_provenance(c),
                retrieval_provenance=memory_provenance(c, cases))
    if len(result) != 24:
        raise ValueError("Expected 8 commits in each of three projects")
    store(REPORT / "case-inputs.json.gz", result)


def parent_order(c):
    return sorted(c["order"], key=lambda i: -c["parent"][i]["killed"])


def shortlist(c):
    n = len(c["order"])
    return parent_order(c)[:max(10, math.ceil(n * .30))]


def instruction(arm):
    return BASE_PROMPT + (RIP if arm not in ("code", "parent") else "") + (
        PARENT if arm not in ("code", "rip_code") else "") + {"prose": PROSE, "retrieved": RETRIEVED}.get(arm, "")


def packet(c, ids, arm):
    files, sites = {}, []
    for ident in ids:
        card = c["cards"][ident].copy()
        patch = card.pop("patch")
        files[card["file"]] = patch
        if arm not in ("code", "rip_code"):
            card["parent"] = c["parent"][ident]
        if arm == "retrieved":
            card["retrieved"] = c["retrieved"][ident]
        sites.append(card)
    result = dict(files=files, sites=sites)
    if arm == "prose":
        result["earlier_notes"] = c["prose"]
    return result


def chunks(c, scope):
    ids = c["order"] if scope == "full" else shortlist(c)
    anonymized = sorted(ids, key=lambda i: hashlib.sha256(("hp-v1/" + i).encode()).digest())
    batch = []
    for ident in anonymized:
        trial = batch + [ident]
        if batch and (len(trial) > 12 or max(len(pack(packet(c, trial, a))) for a in ("prose", "retrieved")) > 42000):
            yield batch
            batch = []
        batch.append(ident)
    if batch:
        yield batch


def write_jobs(stage):
    cases = inputs()
    choice = read(REPORT / "development-choice.json")["selected"] if stage in ("final-qwen","final-sol") else None
    specs = {"development": [("full", DEV_ARMS)],
             "final-qwen": [("full", ("code", "rip_code", "rip_parent", choice)),
                            ("gate", ("code", "rip_parent", choice))],
             "final-sol": [("full", ("code", "rip_code", "rip_parent", choice)),
                           ("gate", ("code", "rip_parent", choice))]}
    rows, mapping = [], {}
    for uid,c in cases.items():
        if c["split"] != ("development" if stage == "development" else "final"):
            continue
        for scope, arms in specs[stage]:
            for bi, ids in enumerate(chunks(c, scope)):
                batch = []
                schema = {"type":"object","properties":{"grades":{"type":"string","pattern":f"^[0-4]{{{len(ids)}}}$"}},
                          "additionalProperties":False,"required":["grades"]}
                for arm in arms:
                    key = f"{uid}/{scope}/{bi:04}/{arm}"
                    batch.append(dict(key=key,pair_group=f"{uid}/{scope}/{bi:04}",system=instruction(arm),prompt=pack(packet(c, ids, arm)),schema=schema))
                    mapping[key] = ids
                rows.append(batch)
    rows.sort(key=lambda b: -sum(len(x["prompt"]) for x in b))
    map_path = WORK/(stage+"-map.json")
    path = WORK/(stage+"-jobs.jsonl")
    jobs = [job for batch in rows for job in batch]
    content = "".join(pack(job)+"\n" for job in jobs)
    if path.exists() and path.read_text()!=content:
        old = {job["key"]: job for job in map(json.loads, path.read_text().splitlines())}
        new = {job["key"]: job for job in jobs}
        added = new.keys() - old.keys()
        if (stage != "final-sol" or not added or not old.keys() <= new.keys()
                or any(old[k] != new[k] for k in old)
                or any(k.split("/")[1] != "full" or k.split("/")[-1] not in ("rip_code","rip_parent",choice)
                       for k in added)):
            raise ValueError("Queued requests changed")
        old_mapping = read(map_path)
        if old_mapping != mapping:
            if set(old_mapping) != set(old) or any(old_mapping[k] != mapping[k] for k in old_mapping):
                raise ValueError("Old packet membership changed")
            atomic_bytes(map_path, pack(mapping).encode())
    else:
        store(map_path, mapping)
    if not path.exists() or path.read_text() != content:
        atomic_bytes(path, content.encode())
    print(stage, len(mapping), "packets", flush=True)


def truth_ids(selected=None):
    manifest = read(ROOT/"datasets/cohort-50/manifest.json")
    labels = {}
    with tarfile.open(ROOT/"datasets/cohort-50"/manifest["archive"]["path"]) as tar:
        for c in manifest["cases"]:
            uid=c["post"]
            if selected is None or uid in selected:
                with tar.extractfile(c["path"]+"/labels.json") as stream:
                    labels[uid] = {k for k, row in json.load(stream).items() if row["relevant"] is True}
    return labels


def scored(stage, cases, truth):
    mapping = read(WORK/(stage+"-map.json"))
    rows = [json.loads(l) for l in (WORK/(stage+"-receipts.jsonl")).read_text().splitlines()]
    if len(rows) != len(mapping) or {r["key"] for r in rows} != mapping.keys():
        raise ValueError(f"Incomplete {stage}")
    by_arm = defaultdict(lambda:defaultdict(dict))
    costs = defaultdict(lambda:dict(input_tokens=0,output_tokens=0,calls=0,cached_input_tokens=0,seconds=0.0))
    for r in rows:
        uid, scope, _, arm = r["key"].split("/")
        name = scope+"/"+arm
        grades = r["answer"]["grades"]
        for ident, digit in zip(mapping[r["key"]], grades, strict=True):
            if ident in by_arm[name][uid]: raise ValueError("Duplicate scored candidate")
            by_arm[name][uid][ident] = int(digit)
        for k in ("input_tokens", "output_tokens", "cached_input_tokens", "seconds"):
            costs[name][k] += r.get(k,0)
        costs[name]["calls"] += 1
    ranks = {}
    for name, grades in by_arm.items():
        ranks[name] = {}
        for uid, values in grades.items():
            c = cases[uid]
            gated = name.startswith("gate/")
            if values.keys() != set(shortlist(c) if gated else c["order"]):
                raise ValueError("Incorrect cohort")
            order = sorted((i for i in c["order"] if i in values),key=lambda i:-values[i])
            if gated: order += [i for i in parent_order(c) if i not in values]
            ranks[name][uid] = [i for i,k in enumerate(order,1) if k in truth[uid]]
    return ranks, costs, rows


def macro(ranks):
    scores = [sum(max(0,21-r) for r in pos)/(20*len(pos)) for pos in ranks.values() if pos]
    return sum(scores)/len(scores) if scores else 0.


def choose():
    cases = inputs()
    rank, cost, _ = scored("development",cases,truth_ids({u for u,c in cases.items() if c["split"]=="development"}))
    values = {n:{"macro":macro(rank["full/"+n]),"input_tokens":cost["full/"+n]["input_tokens"]} for n in ("prose","retrieved")}
    selected = min(values,key=lambda n:(-values[n]["macro"],values[n]["input_tokens"],n))
    store(REPORT/"development-choice.json",dict(selected=selected,comparison=values))
    print("Locked development choice", selected, values,flush=True)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("prepare","development","choose","final-qwen","final-sol"))
    action=ap.parse_args().action
    if action=="prepare": prepare()
    elif action=="choose": choose()
    else: write_jobs(action)
