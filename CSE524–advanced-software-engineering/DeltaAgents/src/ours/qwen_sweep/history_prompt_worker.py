"""Grade history-ranking packets with a local Qwen3-8B model and a shared JSONL queue.

Workers on separate GPUs use the same input, output and batch size. Input order
defines the fixed batches, so keep paired conditions together when preparing jobs.
The seconds field allocates the inference wall time equally to rows in a batch.
Use the Unix timestamp intervals for elapsed time across concurrent workers.
"""
import argparse
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import importlib.metadata
from itertools import groupby
import json
import os
from pathlib import Path
import time

from jsonschema.validators import validator_for
from run_vllm_paired_rank import MODELS, digest, encode


MODEL, REVISION = MODELS["qwen8"]
SEED = 2021
OUTPUT_TOKENS = 650
ENGINE_ARGS = dict(
    dtype="bfloat16", generation_config="vllm", seed=SEED, max_model_len=24576,
    max_num_seqs=8, max_num_batched_tokens=16384, gpu_memory_utilization=.72,
    enable_prefix_caching=False, enforce_eager=True, disable_log_stats=True,
    structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True},
)
RUNTIME = dict(model=MODEL, revision=REVISION, engine=ENGINE_ARGS, temperature=0,
               max_tokens=OUTPUT_TOKENS, batch_invariant=True, enable_thinking=False,
               vllm=importlib.metadata.version("vllm"), torch=importlib.metadata.version("torch"))


@lru_cache(maxsize=256)
def validator(schema_text):
    schema = json.loads(schema_text)
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def read_jobs(path, batch_size):
    jobs = {}
    with path.open() as source:
        for number, line in enumerate(source, 1):
            job = json.loads(line)
            key = job["key"]
            if not isinstance(key, str) or not key or key in jobs:
                raise ValueError(f"Missing or duplicate string key at {path}:{number}")
            if not isinstance(job["system"], str):
                raise ValueError(f"Invalid system message for {key}")
            if not isinstance(job["prompt"], str):
                job["prompt"] = encode(job["prompt"])
            job["validator"] = validator(encode(job["schema"]))
            job["signature"] = digest(encode([RUNTIME, job["system"], job["prompt"], job["schema"]]))
            jobs[key] = job
    ordered = list(jobs.values())
    if any("pair_group" in job for job in ordered):
        groups = set()
        batches = []
        for group, rows in groupby(ordered, key=lambda job: job.get("pair_group")):
            batch = list(rows)
            if not isinstance(group, str) or not group or group in groups:
                raise ValueError(f"Missing or noncontiguous pair_group {group!r}")
            if len(batch) > batch_size:
                raise ValueError(f"pair_group {group!r} has {len(batch)} packets, limit {batch_size}")
            batches.append(batch)
            groups.add(group)
    else:
        batches = [ordered[i:i + batch_size] for i in range(0, len(ordered), batch_size)]
    for batch in batches:
        batch_id = digest(encode([(job["key"], job["signature"]) for job in batch]))
        for job in batch:
            job["batch_id"] = batch_id
    return jobs, batches


@contextmanager
def output_lock(output):
    fcntl.flock(output, fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(output, fcntl.LOCK_UN)


def read_receipts(output, offset, jobs, done):
    """Read concurrently appended rows while holding the output lock."""
    output.seek(offset)
    while line := output.readline():
        if not line.endswith(b"\n"):
            # The previous process stopped partway through its append.
            output.truncate(offset)
            break
        receipt = json.loads(line)
        key = receipt["key"]
        job = jobs.get(key)
        if (not job or key in done or receipt["signature"] != job["signature"]
                or receipt["batch_id"] != job["batch_id"]):
            raise ValueError(f"Unexpected, duplicate or changed receipt for {key}")
        job["validator"].validate(receipt["answer"])
        done[key] = receipt["answer"]
        offset = output.tell()
    return offset


def load_engine():
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one assigned GPU before starting the worker")
    os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from huggingface_hub.constants import HF_HUB_CACHE
    from vllm import LLM, envs
    if not envs.VLLM_BATCH_INVARIANT:
        raise ValueError("This worker requires VLLM_BATCH_INVARIANT=1")
    weights = Path(HF_HUB_CACHE) / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    if not weights.is_dir():
        raise FileNotFoundError(weights)
    return LLM(model=str(weights), **ENGINE_ARGS)


def predict(engine, batch):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    messages = [[dict(role="system", content=job["system"]), dict(role="user", content=job["prompt"])]
                for job in batch]
    params = [SamplingParams(temperature=0, seed=SEED, max_tokens=OUTPUT_TOKENS,
                             structured_outputs=StructuredOutputsParams(json=job["schema"]))
              for job in batch]
    started = time.time()
    tick = time.monotonic()
    replies = engine.chat(messages, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    elapsed = time.monotonic() - tick
    finished = time.time()
    receipts = []
    for job, response in zip(batch, replies, strict=True):
        sample, = response.outputs
        if sample.finish_reason != "stop":
            raise RuntimeError(f"{job['key']} stopped with {sample.finish_reason}")
        answer = json.loads(sample.text)
        job["validator"].validate(answer)
        receipts.append(dict(key=job["key"], signature=job["signature"], answer=answer,
                             input_tokens=len(response.prompt_token_ids), output_tokens=len(sample.token_ids),
                             finish_reason=sample.finish_reason, calls=1, seconds=elapsed / len(batch),
                             batch_id=job["batch_id"], pair_group=job.get("pair_group"),
                             batch_size=len(batch), batch_seconds=elapsed,
                             batch_started_unix=started, batch_finished_unix=finished))
    return receipts


def run(source, target, batch_size):
    jobs, batches = read_jobs(source, batch_size)
    target.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    offset = 0
    worker_started = time.time()
    engine = None
    with target.open("a+b") as output:
        for index, batch in enumerate(batches):
            # POSIX byte-range locks reserve work. An independent flock protects appends.
            try:
                fcntl.lockf(output, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, index)
            except BlockingIOError:
                continue
            try:
                with output_lock(output):
                    offset = read_receipts(output, offset, jobs, done)
                if all(job["key"] in done for job in batch):
                    continue
                if engine is None:
                    engine = load_engine()
                    model_ready = time.time()
                    worker = dict(runtime=RUNTIME, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                                  worker_pid=os.getpid(), worker_started_unix=worker_started,
                                  model_ready_unix=model_ready)
                receipts = predict(engine, batch)
                with output_lock(output):
                    offset = read_receipts(output, offset, jobs, done)
                    for row in receipts:
                        if row["key"] in done and done[row["key"]] != row["answer"]:
                            raise ValueError(f"Resumed batch changed the answer for {row['key']}")
                    fresh = [row for row in receipts if row["key"] not in done]
                    output.write(b"".join((encode(dict(row, **worker)) + "\n").encode() for row in fresh))
                    output.flush()
                    os.fsync(output.fileno())
                    offset = output.tell()
                    done.update((row["key"], row["answer"]) for row in fresh)
                print(f"Batch {index + 1}/{len(batches)}, {len(done)}/{len(jobs)} packets saved", flush=True)
            finally:
                fcntl.lockf(output, fcntl.LOCK_UN, 1, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1 or args.input.resolve() == args.output.resolve():
        parser.error("Supply a positive batch size and distinct input/output paths")
    run(args.input, args.output, args.batch_size)
