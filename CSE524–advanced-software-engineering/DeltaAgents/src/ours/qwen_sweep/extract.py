"""Local Qwen structured semantic extraction. Each GPU claims the next available batch."""
import argparse
import csv
import fcntl
import gzip
import json
import os
import re
import subprocess
import time
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from cohort_data import BATCH, CACHE, EXTRA, PROJECTS, RADII, REVISION, HistoricalSource, read, save
from ours.llm_augmentation.pipeline import checked_mutant_result, mutant_context
from ours.llm_augmentation.semantics import SCHEMAS, canonical, request_payload, validate_response


def tasks(cases):
    work = []
    for case in sorted(cases, key=lambda c: -c["size"]):
        for lo in range(0, case["size"], BATCH):
            for radius in RADII:
                for adaptive in (True, False):
                    name = f'{case["post"]}-{lo:04}-{radius:02}-{int(adaptive)}'
                    work.append((name, case, lo, radius, adaptive))
    return work


def pack(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(gzip.compress(canonical(data).encode(), compresslevel=2, mtime=0))
    Path(tmp.name).replace(path)


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


class LocalQwen:
    def __init__(self, model_id=None, revision=REVISION):
        from huggingface_hub import snapshot_download
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        from cohort_data import MODEL_ID
        if model_id is None:
            weights = snapshot_download(MODEL_ID, revision=revision, local_files_only=True)
        else:
            from huggingface_hub.constants import HF_HUB_CACHE
            folder = "models--" + model_id.replace("/", "--")
            weights = str(Path(HF_HUB_CACHE) / folder / "snapshots" / revision)
        self.engine = LLM(model=weights, dtype="bfloat16", tensor_parallel_size=1,
                          max_model_len=16384, max_num_seqs=BATCH, gpu_memory_utilization=.70,
                          max_num_batched_tokens=8192, enable_prefix_caching=True,
                          seed=2021, disable_log_stats=True)
        self.params = {}
        self.system = {}
        for stage, schema in SCHEMAS.items():
            self.params[stage] = SamplingParams(temperature=0, max_tokens=1536,
                structured_outputs=StructuredOutputsParams(json=schema))
            self.system[stage] = (request_payload(stage, {})["instructions"] +
                " Return only JSON. Use short descriptions. Use zero and an empty path when no additional source is needed. "
                "For a source edit the column is the zero-based byte column. The required fields and choices are: " + canonical(schema))

    def batch(self, stage, contexts):
        if not contexts:
            return [], dict(requests=0, input_tokens=0, output_tokens=0, seconds=0)
        messages = [[{"role":"system", "content":self.system[stage]},
                     {"role":"user", "content":canonical(context)}] for context in contexts]
        start = time.monotonic()
        replies = self.engine.chat(messages, self.params[stage], use_tqdm=False,
                                   chat_template_kwargs={"enable_thinking":False})
        results = []
        for out in replies:
            response = out.outputs[0]
            if response.finish_reason != "stop":
                raise RuntimeError(f"Truncated {stage} completion, request {out.request_id}")
            result = json.loads(response.text)
            validate_response(stage, result)
            results.append(result)
        if len(results) != len(contexts):
            raise RuntimeError("Incomplete batch")
        return results, dict(requests=len(replies), seconds=time.monotonic()-start,
                             input_tokens=sum(len(o.prompt_token_ids) for o in replies),
                             output_tokens=sum(len(o.outputs[0].token_ids) for o in replies))


@lru_cache(maxsize=2)
def source_for(project):
    return HistoricalSource(CACHE / project / "source.git",
                            ["src" if project == PROJECTS[0] else "src/main/java"])


@lru_cache(maxsize=34)
def plan(path):
    return read(Path(path) / "plan.json")


def run_batch(model, work, case, lo, radius, adaptive, *, source=None):
    source = source if source is not None else source_for(case["project"])
    sha = case["post"]
    folder = Path(case["path"])
    intent = read(work / "intents" / (sha + ".json"))["result"]
    clipped = read(folder / "evidence.json")["diff_truncated"]
    rows = plan(case["path"])["candidates"][lo:lo+BATCH]
    contexts = []
    for r in rows:
        window = source.window(sha, r["file"], r["line"], radius)
        edit = dict(path=r["file"], line=r["line"], column=r["column"], function=r["function"],
                    original=r["original"], replacement=r["replacement"], representation="source")
        contexts.append(mutant_context(intent, edit, window, clipped, adaptive))
    initial, cost = model.batch("mutant_semantics", contexts)
    output = {"ids":[r["id"] for r in rows], "initial":initial, "cost":cost, "settings":{}}
    for extra in (EXTRA[1:] if adaptive else (0,)):
        followups, slots = [], []
        for i, (raw, ctx) in enumerate(zip(initial, contexts, strict=True)):
            request = raw["extra_context"]
            path = request["path"]
            if not extra or not path or not source.allowed(path):
                continue
            anchor = request["line"] or (ctx["mutation"]["line"] if path == ctx["mutation"]["path"] else 1)
            try:
                additional = source.window(sha, path, anchor, extra)
            except ValueError:
                continue
            if additional != ctx["source_windows"][0]:
                slots.append(i)
                followups.append({**ctx, "source_windows":ctx["source_windows"]+[additional], "final_pass":True})
        final, follow_cost = model.batch("mutant_semantics", followups)
        decisions = [checked_mutant_result(raw, ctx["source_windows"]) for raw,ctx in zip(initial, contexts, strict=True)]
        for i, raw, ctx in zip(slots, final, followups, strict=True):
            decisions[i] = checked_mutant_result(raw, ctx["source_windows"])
        output["settings"][str(extra)] = dict(decisions=decisions, slots=slots, followup=final, cost=follow_cost)
    return output


def claim(path):
    if path.exists():
        return None
    lock_dir = path.parent / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    handle = (lock_dir / (path.name + ".lock")).open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    if path.exists():
        handle.close()
        return None
    return handle


def worker(work, gpu):
    details = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid,name",
                                       "--format=csv,noheader"],text=True)
    uuid, gpu_name = [s.strip() for s in next(csv.reader([details.strip()]))]
    leases = Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    leases.mkdir(parents=True, exist_ok=True)
    with (leases / (uuid + ".lock")).open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        while True:
            names = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=process_name",
                                              "--format=csv,noheader"],text=True).splitlines()
            if not any(n.strip() and not re.fullmatch(r"GPU\d+", n.strip()) for n in names):
                break
            time.sleep(5)
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        start = time.monotonic()
        model = LocalQwen()
        import vllm, torch
        save(work/f"gpu-{gpu}.json", dict(gpu=gpu, uuid=uuid, name=gpu_name, vllm=vllm.__version__,
                                           torch=str(torch.__version__), load_seconds=time.monotonic()-start))
        cases = read(work / "protocol.json")["cases"]
        for case in sorted(cases, key=lambda c: -c["size"]):
            path = work/"intents"/(case["post"]+".json")
            lock = claim(path)
            if lock:
                with lock:
                    result, cost = model.batch("commit_intent", [read(Path(case["path"])/"evidence.json")])
                    save(path, dict(result=result[0], cost=cost, gpu=gpu))
        jobs = tasks(cases)
        while True:
            missing = False
            for name, case, lo, radius, adaptive in jobs:
                path = work/"batches"/(name+".json.gz")
                if path.exists():
                    continue
                missing = True
                if not (work/"intents"/(case["post"]+".json")).is_file():
                    continue
                lock = claim(path)
                if lock:
                    with lock:
                        data = run_batch(model, work, case, lo, radius, adaptive)
                        pack(path, {**data, "gpu":gpu, "name":name})
                        print(f"Finished {name}: {len(data['ids'])} candidates", flush=True)
            if not missing:
                return
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("gpu", type=int)
    args = parser.parse_args()
    worker(args.work, args.gpu)
