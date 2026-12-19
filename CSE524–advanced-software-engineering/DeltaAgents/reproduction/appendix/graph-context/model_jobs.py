"""Construct label-blind, signed model inputs for the graph-context comparison."""

import hashlib
import json
import sys
from pathlib import Path

SWEEP = Path(__file__).resolve().parents[3] / "src/ours/qwen_sweep"
sys.path.insert(0, str(SWEEP))
import history_prompt_study as study
import sol_rip_50 as original

WORK = study.WORK.parent / "graph-50"
REPORT = original.REPORT.parent / "graph-50"


def baseline():
    cases = original.compressed(original.REPORT / "inputs.json.gz")
    jobs, groups = original.packets(cases)
    controls = {k: v for k, v in jobs.items() if k.endswith("/rip_parent")}
    members = {k: groups[k] for k in controls}
    if len(controls) != 358 or sum(map(len, members.values())) != 4007:
        raise ValueError("Published full-cohort baseline dimensions changed")
    return cases, controls, members


def reused(controls, members):
    history = original.compressed(study.REPORT / "graded-receipts.json.gz")["stages"]
    fresh = original.compressed(original.REPORT / "fresh-receipts.json.gz")
    sources = [
        (stage, history[stage]["receipts"], history[stage]["runtimes"], model)
        for stage, model in (("development", "qwen"), ("final-qwen", "qwen"), ("final-sol", "sol"))
    ]
    sources.append(("sol-rip-50", fresh["rows"], fresh["runtimes"], "sol"))
    rows = {"qwen": {}, "sol": {}}
    for stage, receipts, runtimes, model in sources:
        for row in receipts:
            key = row["key"]
            if key not in controls:
                continue
            runtime = runtimes[row["runtime_id"]]
            if original.checksum(runtime) != row["runtime_id"] or key in rows[model]:
                raise ValueError(f"Unidentified runtime or duplicate receipt for {key}")
            original.validate(row, controls[key], members[key], runtime)
            rows[model][key] = dict(row, runtime=runtime, source=stage)
    if rows["sol"].keys() != controls.keys() or len(rows["qwen"]) != 206:
        raise ValueError("Published control coverage changed")
    return rows


def parity_keys(qwen):
    # Fixed blinded parity check on old prompts under the new GPU batch composition.
    return {
        key
        for stage in ("development", "final-qwen")
        for key in sorted(
            (k for k, row in qwen.items() if row["source"] == stage),
            key=lambda k: original.checksum(["graph-50-batch-parity-v1", k]),
        )[:4]
    }


def write_jobs(stem, rows):
    # Only the GPU inference batch changes. Per-prompt grades, candidate ordering, schema and identity are fixed.
    rows = [{k: v for k, v in row.items() if k != "pair_group"} for row in rows]
    content = "".join(study.pack(row) + "\n" for row in rows).encode()
    path = WORK / (stem + "-jobs.jsonl")
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Changed jobs during replay: {path}")
    study.atomic_bytes(path, content)
    return rows


def prepare_control():
    _, controls, members = baseline()
    qwen = reused(controls, members)["qwen"]
    parity = parity_keys(qwen)
    jobs = write_jobs("qwen-control", (r for k, r in controls.items() if k not in qwen or k in parity))
    registration = dict(
        control_sha256=original.checksum(controls),
        members_sha256=original.checksum(members),
        qwen_jobs_sha256=original.checksum(jobs),
        reused_qwen=len(qwen),
        reused_sol=len(controls),
        fresh_qwen=len(jobs) - len(parity),
        qwen_batch_parity=sorted(parity),
    )
    study.store(REPORT / "control-registration.json", registration)
    print(f"{len(jobs) - len(parity)} missing Qwen packets and {len(parity)} parity checks", flush=True)


GRAPH_DESCRIPTION = (
    " Each site also includes graph, with compiler-derived relations for the parent (pre) and child (post) revision. "
    "A path is a static possibility. from gives its first endpoint; nodes and edges are ordered, and a missing path "
    "within 12 steps is inconclusive. Unavailable mappings are marked explicitly."
)
MISSING = {"no_path_within_12", "no_mapped_edit", "unmapped_site"}
PATHS = {"dependency_or_call", "control_flow", "same_compiled_location"}
EDGES = {"data", "argument", "result", "control", "call", "return", "cfg", "cfg_exception"}


def checked_graph(graph):
    if set(graph) != {"pre", "post"}:
        raise ValueError("Missing paired graph revisions")
    for side in graph.values():
        if side["status"] in MISSING:
            if set(side) != {"status"}:
                raise ValueError("Unexpected fields on unavailable path")
        elif (
            side["status"] not in PATHS
            or set(side) != {"status", "nodes", "edges", "from", "edit_text"}
            or side["from"] not in {"site", "edit"}
            or not 0 <= len(side["edges"]) <= 12
            or len(side["nodes"]) != len(side["edges"]) + 1
            or set(side["edges"]) - EDGES
            or not all(isinstance(n, str) for n in side["nodes"])
            or not isinstance(side["edit_text"], str)
        ):
            raise ValueError("Invalid graph path payload")
    return graph


def with_graph(controls, members, evidence):
    jobs = {}
    for old_key, job in controls.items():
        uid, _, index, _ = old_key.split("/")
        key = f"{uid}/full/{index}/rip_parent_graph"
        body = json.loads(job["prompt"])
        for card, ident in zip(body["sites"], members[old_key], strict=True):
            if "graph" in card:
                raise ValueError("Original input already has graph payload")
            card["graph"] = checked_graph(evidence[uid][ident])
        jobs[key] = dict(job, key=key, system=job["system"] + GRAPH_DESCRIPTION, prompt=study.pack(body))
        for card in body["sites"]:
            del card["graph"]
        if study.pack(body) != job["prompt"]:
            raise ValueError("Other blind input fields changed")
    return jobs


def preflight(jobs, reused_qwen):
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer

    runtime = next(iter(reused_qwen.values()))["runtime"]
    snapshot = (
        Path(HF_HUB_CACHE)
        / ("models--" + runtime["model"].replace("/", "--"))
        / "snapshots"
        / runtime["revision"]
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)

    def lengths(block):
        messages = [
            [dict(role="system", content=r["system"]), dict(role="user", content=r["prompt"])] for r in block
        ]
        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            padding=False,
        )
        return [len(row) for row in encoded["input_ids"]]

    _, controls, _ = baseline()
    parity = sorted(parity_keys(reused_qwen))
    if lengths([controls[k] for k in parity]) != [reused_qwen[k]["input_tokens"] for k in parity]:
        raise ValueError("Tokenizer cannot reproduce observed Qwen token counts")
    values = list(jobs.values())
    sizes = [n for i in range(0, len(values), 8) for n in lengths(values[i : i + 8])]
    limit = runtime["engine"]["max_model_len"] - runtime["max_tokens"]
    if max(sizes) > limit:
        raise ValueError(f"Prompt exceeds reserved context: {max(sizes)} > {limit}")
    return dict(
        max_qwen_input=max(sizes),
        total_qwen_input=sum(sizes),
        input_limit=limit,
        qwen_input_lengths_sha256=original.checksum(dict(zip(jobs, sizes, strict=True))),
    )


def prepare_graph():
    cases, controls, members = baseline()
    archived = REPORT / "graph-evidence.json.gz"
    evidence = (
        original.compressed(archived)
        if archived.is_file()
        else {uid: study.read(WORK / "evidence" / f"{uid}.json") for uid in cases}
    )
    if cases.keys() != evidence.keys() or any(
        set(c["order"]) != set(evidence[uid]) for uid, c in cases.items()
    ):
        raise ValueError("Graph evidence must cover the identical 50-commit candidate universe")
    jobs = with_graph(controls, members, evidence)
    qwen = reused(controls, members)["qwen"]
    sizes = preflight(jobs, qwen)
    registration = dict(
        control_sha256=original.checksum(controls),
        members_sha256=original.checksum(members),
        graph_jobs_sha256=original.checksum(jobs),
        graph_evidence_sha256=original.checksum(evidence),
        protocol_sha256=hashlib.sha256((REPORT / "model-protocol.md").read_bytes()).hexdigest(),
        commits=len(cases),
        packets=len(jobs),
        candidates=sum(len(c["order"]) for c in cases.values()),
        **sizes,
    )
    study.store(archived, evidence)
    study.store(REPORT / "model-registration.json", registration)
    for stage in ("qwen-graph", "sol-graph"):
        write_jobs(stage, jobs.values())
    print(registration, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", nargs="?", choices=("control", "graph"), default="control")
    if parser.parse_args().condition == "graph":
        prepare_graph()
    else:
        prepare_control()
