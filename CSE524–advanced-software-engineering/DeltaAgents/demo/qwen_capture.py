"""Verify, reconstruct, or recapture the Coreutils-12 Qwen filter trace."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__:
    from .evidence import DATASET, MANIFEST, RECEIPTS, ROOT, _read_case
else:
    from evidence import DATASET, MANIFEST, RECEIPTS, ROOT, _read_case

COMMIT = "7380cf792aa35b9328519c5f374036d5260704cb"
MUTANT = "15ee412c7972e3a4"
TEST = "cut/049 --complement -c 1"
PROJECT = "coreutils-18"
TRACE = ROOT / "demo/traces/qwen.json"
SIGNATURE_MODEL = "qwen8"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def verify_signature(system, packet, schema, expected, index):
    signed = encode([SIGNATURE_MODEL, system, packet, schema]).encode()
    if hashlib.sha256(signed).hexdigest() != expected:
        raise ValueError(f"Original prompt signature differs for job {index}")


def verified_jobs(artifact):
    """Check all portable batch signatures and the recorded delta stream."""
    system = artifact["system"]
    featured = json.loads(artifact["prompt"])
    source = artifact["batch_jobs"]
    if len(source) != artifact["batch_size"] or len(source) != 4:
        raise ValueError("Original Coreutils batch size changed")
    jobs = []
    for index, row in enumerate(source):
        packet = {"candidates": row["candidates"], "test_groups": featured["test_groups"]}
        verify_signature(system, packet, row["schema"], row["receipt"]["signature"], index)
        jobs.append({
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": encode(packet)}],
            "schema": row["schema"],
            "original": row["receipt"],
        })
    target = jobs[artifact["job_index"]]
    if (
        target["messages"][1]["content"] != artifact["prompt"]
        or target["original"]["signature"] != artifact["prompt_signature"]
        or target["schema"] != artifact["schema"]
        or {k: target["original"][k] for k in ("answer", "usage")} != artifact["archived"]
    ):
        raise ValueError("Featured prompt differs from its verified batch job")

    capture = artifact["capture"]
    alias, group = artifact["alias"], artifact["test_group_index"]
    events = capture["events"]
    times = [event["seconds"] for event in events]
    visible = [event["seconds"] for event in events if event["text"]]
    if (
        not visible
        or times != sorted(times)
        or times[0] < capture["started_seconds"]
        or times[-1] > capture["elapsed_seconds"]
        or visible[0] != capture["first_text_seconds"]
        or visible[-1] != capture["last_text_seconds"]
        or "".join(event["text"] for event in events) != capture["output"]
        or sum(len(event["token_ids"]) for event in events) != capture["output_tokens"]
        or json.loads(capture["output"]) != capture["answer"]
        or (capture["answer"] == artifact["archived"]["answer"]) != artifact["matches_archived_answer"]
        or capture["input_tokens"] != artifact["archived"]["usage"]["input_tokens"]
        or int(capture["answer"][alias][group]) != artifact["test_group_grade"]
        or int(artifact["archived"]["answer"][alias][group]) != artifact["archived_test_group_grade"]
    ):
        raise ValueError("Recorded stream does not match its output or timing summary")
    return jobs


class BatchReady(Exception):
    """Finish prompt construction before running a model or writing a decision."""


class PromptCollector:
    project = PROJECT
    model = SIGNATURE_MODEL

    def requests(self, prefix, system, jobs):
        self.system = system
        self.jobs = jobs
        raise BatchReady


def reconstruct(original_receipts):
    import gzip

    sys.path.insert(0, str(ROOT / "src/ours/qwen_sweep"))
    import run_proposal_50 as benchmark
    from codex_blind import key
    from filtering import test_context

    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    entry = next(row for row in manifest["cases"] if row["post"] == COMMIT)
    with gzip.open(ROOT / RECEIPTS, "rt", encoding="utf-8") as stream:
        selected = json.load(stream)[COMMIT]["chosen"]
    with tarfile.open(ROOT / DATASET / manifest["archive"]["path"]) as archive:
        plan = _read_case(archive, entry["path"], "plan")
        parent = _read_case(archive, entry["path"], "initial/pre")
    eligible = sorted(test for test, result in parent["original"].items() if result is not None)
    collector = PromptCollector()
    original_root, original_repo_for = benchmark.ROOT, benchmark.repo_for
    with TemporaryDirectory(prefix="gdm-qwen-prompt-") as directory:
        work = Path(directory)
        with tarfile.open(ROOT / "datasets/coreutils-18/source.git.tar.gz") as archive:
            archive.extractall(work, filter="data")
        benchmark.ROOT = work
        benchmark.repo_for = lambda case: work / "source.git"
        try:
            groups = test_context(plan, benchmark.repo_for(entry), eligible)
            cards = benchmark.candidate_cards(entry, plan)
            try:
                benchmark.filter_model(collector, entry, cards, groups, {}, selected, "code_only", [])
            except BatchReady:
                pass
        finally:
            benchmark.ROOT, benchmark.repo_for = original_root, original_repo_for

    group_index = next(i for i, (_, tests, _) in enumerate(groups) if TEST in tests)
    alias = key("proposal50/filter/" + MUTANT)[:12]
    jobs = []
    for index, ((packet, schema), original) in enumerate(zip(collector.jobs, original_receipts, strict=True)):
        verify_signature(collector.system, packet, schema, original["signature"], index)
        messages = [
            {"role": "system", "content": collector.system},
            {"role": "user", "content": encode(packet)},
        ]
        jobs.append({"messages": messages, "schema": schema, "original": original})
    job_index = next(i for i, job in enumerate(jobs) if alias in job["schema"]["required"])
    assert len(jobs) == 4 and len(groups) <= 16, "Original Coreutils batch layout changed"
    family, tests, sample = groups[group_index]
    return jobs, job_index, {
        "case": "coreutils-12",
        "commit": COMMIT,
        "mutant": MUTANT,
        "test": TEST,
        "model": benchmark.MODEL_ID,
        "revision": benchmark.REVISION,
        "alias": alias,
        "test_group_index": group_index,
        "test_group": {"family": family, "test_ids": tests, "source_example": sample},
    }


def local_weights(artifact):
    from huggingface_hub.constants import HF_HUB_CACHE

    weights = Path(HF_HUB_CACHE) / ("models--" + artifact["model"].replace("/", "--")) / "snapshots" / artifact["revision"]
    if not weights.is_dir():
        raise FileNotFoundError("Pinned Qwen3-8B weights must be available in the local Hugging Face cache")
    return weights


def load_engine(weights):
    from vllm import LLM

    return LLM(
        model=str(weights), dtype="bfloat16", max_model_len=24576, max_num_seqs=8,
        max_num_batched_tokens=16384, gpu_memory_utilization=.72, seed=2021,
        enable_prefix_caching=True, disable_log_stats=True,
        structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True},
    )


def iter_batch(engine, jobs):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams

    params = [
        SamplingParams(
            temperature=0, seed=2021, max_tokens=650,
            structured_outputs=StructuredOutputsParams(json=job["schema"]),
            output_kind=RequestOutputKind.DELTA,
        ) for job in jobs
    ]
    # LLM.chat uses this renderer but forces FINAL_ONLY when it enqueues.
    for index, (job, sampling) in enumerate(zip(jobs, params, strict=True)):
        rendered = engine._preprocess_chat_one(
            job["messages"], chat_template=None, chat_template_content_format="auto",
            chat_template_kwargs={"enable_thinking": False}, add_generation_prompt=True,
            continue_final_message=False, tools=None, tokenization_kwargs=None,
            mm_processor_kwargs=None,
        )
        engine.llm_engine.add_request(str(index), rendered, sampling)
    while engine.llm_engine.has_unfinished_requests():
        yield from engine.llm_engine.step()


def capture_batch(jobs, weights):
    import torch
    import vllm

    engine = load_engine(weights)
    ids = [str(index) for index in range(len(jobs))]
    traces = {
        key: {"events": [], "input_tokens": None, "started_seconds": 0.0, "elapsed_seconds": None}
        for key in ids
    }
    started = perf_counter()
    for reply in iter_batch(engine, jobs):
        elapsed = perf_counter() - started
        trace = traces[reply.request_id]
        if reply.prompt_token_ids is not None:
            trace["input_tokens"] = len(reply.prompt_token_ids)
        output = reply.outputs[0]
        if output.text or output.token_ids:
            trace["events"].append({
                "seconds": elapsed, "text": output.text, "token_ids": list(output.token_ids),
            })
        if reply.finished:
            if output.finish_reason != "stop":
                raise RuntimeError(f"Unexpected finish reason for {reply.request_id}: {output.finish_reason}")
            trace["elapsed_seconds"] = elapsed

    for key, job in zip(ids, jobs, strict=True):
        trace = traces[key]
        chunks = trace["events"]
        trace["output"] = "".join(chunk["text"] for chunk in chunks)
        trace["answer"] = json.loads(trace["output"])
        trace["output_tokens"] = sum(len(chunk["token_ids"]) for chunk in chunks)
        visible = [chunk["seconds"] for chunk in chunks if chunk["text"]]
        trace["first_text_seconds"], trace["last_text_seconds"] = visible[0], visible[-1]
        if trace["input_tokens"] != job["original"]["usage"]["input_tokens"]:
            raise ValueError("Chat template produced a different number of input tokens")
    return [traces[key] for key in ids], vllm.__version__, torch.cuda.get_device_name(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=TRACE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify the portable prompts and stream on CPU")
    mode.add_argument("--reconstruct", action="store_true", help="Rebuild prompts from source with benchmark Python dependencies")
    args = parser.parse_args()
    artifact = json.loads(TRACE.read_bytes())
    jobs = verified_jobs(artifact)
    index = artifact["job_index"]
    job = jobs[index]
    if args.verify_only:
        print(f"Verified {len(jobs)} original prompt signatures and the captured stream; target job {index}, alias {artifact['alias']}")
        return
    if args.reconstruct:
        recreated, target, _ = reconstruct([job["original"] for job in jobs])
        if recreated != jobs or target != index:
            raise ValueError("Portable batch differs from the reconstructed source prompts")
        print(f"Reconstructed {len(jobs)} original prompt signatures from the tracked source and observations")
        return

    traces, engine, hardware = capture_batch(jobs, local_weights(artifact))
    capture = traces[index]
    original = job["original"]
    group_index = artifact["test_group_index"]
    alias = artifact["alias"]
    artifact.update(
        engine=f"vLLM {engine}", hardware=hardware, batch_size=len(jobs), job_index=index,
        system=job["messages"][0]["content"], prompt=job["messages"][1]["content"],
        schema=job["schema"], prompt_signature=original["signature"],
        archived={name: original[name] for name in ("answer", "usage")},
        capture=capture, matches_archived_answer=capture["answer"] == original["answer"],
        test_group_grade=int(capture["answer"][alias][group_index]),
        archived_test_group_grade=int(original["answer"][alias][group_index]),
    )
    args.output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Captured {capture['output_tokens']} tokens in {capture['elapsed_seconds']:.3f}s: {args.output}")


if __name__ == "__main__":
    main()
