"""Run matched local ranking with greedy, batch-invariant vLLM inference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT / ".local/datasets/mutation-selection"
OUT = CACHE / "vllm-paired-bi-v3"
CPU_PYTHON = CACHE / "model-env/bin/python"
GPU_PYTHON = Path.home() / ".conda/envs/autoresearch-agent/bin/python"
CONTEXT = 40960
OUTPUT_TOKENS = 1280
WIDTHS = ("pair8", "pair24")
MODELS = {
    "qwen8": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "qwen4": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "coder30": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"),
    "qwen32": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
}


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


FORMAT = (
    'Output format override: return one JSON object with every candidate ID as a key. '
    'Each value must be "rank/tier", such as "1/4". Assign ranks from 1 (best) to the '
    'number of candidates (worst), with a separate tier from 0 to 4. Assess all candidates.'
)


def schema(ids):
    values = [f"{rank}/{tier}" for rank in range(1,len(ids)+1) for tier in range(5)]
    fields = {alias: {"type":"string", "enum": values} for alias in ids}
    return dict(type="object",properties=fields,required=ids,additionalProperties=False)


def prepare():
    from run_sol_direct_rank import packet_names
    from run_sol_paired_rank import COMMON, CONFIGS, PREFIX, RUN, make_packets
    from run_sol_sweep import cohorts
    cases = [c for c in cohorts() if c["split"] != "history"]
    make_packets(cases, WIDTHS)
    jobs = []
    for stage in ("development", "holdout"):
        for variant in WIDTHS:
            radius, instruction = CONFIGS[variant]
            for case in cases:
                if case["split"] != stage:
                    continue
                for name in packet_names(case):
                    path = RUN / f"{PREFIX}/packets/r{radius}/{name}.json"
                    packet = read(path)
                    user = encode(packet)
                    job = dict(variant=variant, name=name, stage=stage, project=case["project"],
                               system=COMMON+"\n"+instruction+"\n"+FORMAT, ids=sorted(packet["candidates"]), path=str(path),
                               content_hash=digest(user))
                    jobs.append(job)
    save(OUT/"protocol.json", dict(widths=WIDTHS, models=MODELS, jobs=jobs,
         settings=dict(bi=1, dtype="bfloat16", seed=2021, temperature=0,
                       thinking=False, context=CONTEXT, max_output=OUTPUT_TOKENS,
                       scheduler_batch=8, tensor_parallel_size=1, runner="v1", multiprocessing=False,
                       structured_output="xgrammar compact JSON, required IDs")))
    return jobs


def answer_file(model, variant, name):
    return OUT / model / "answers" / variant / (name+".json")


def parsed_ranking(text, ids):
    try:
        rows = json.loads(text)
        if rows.keys() != set(ids):
            raise ValueError("Candidate keys missing or unexpected")
        scores = {alias:tuple(map(int, value.split("/"))) for alias,value in rows.items()}
        if not all(1 <= r <= len(ids) and 0 <= t <= 4 for r,t in scores.values()):
            raise ValueError("Invalid rank or tier")
    except (ValueError,AttributeError,TypeError):
        return [{"id":alias,"tier":-1} for alias in ids],False,len(ids),0
    ranked = sorted(ids,key=lambda alias:(scores[alias][0],-scores[alias][1],alias))
    ties = len(ids)-len({value[0] for value in scores.values()})
    return [{"id":alias,"tier":scores[alias][1]} for alias in ranked],True,0,ties


def run_model(model, physical_gpu, *, output=None, history_only=False):
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        raise RuntimeError("Batch invariance must be enabled before importing vLLM")
    from huggingface_hub.constants import HF_HUB_CACHE
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, envs
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import StructuredOutputsParams

    if not envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError("vLLM did not enable batch invariance")
    name, revision = MODELS[model]
    weights = Path(HF_HUB_CACHE) / ("models--"+name.replace("/","--")) / "snapshots" / revision
    tok = AutoTokenizer.from_pretrained(str(weights),local_files_only=True)
    output = OUT if output is None else output
    raw = read(output/"protocol.json")
    jobs, longest = {}, 0
    for row in raw["jobs"]:
        user = encode(read(Path(row["path"])))
        if digest(user) != row["content_hash"]:
            raise ValueError("Source packet changed")
        prompt = tok.apply_chat_template([{"role":"system","content":row["system"]},
                                          {"role":"user","content":user}],
                                         tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if user not in prompt or row["system"] not in prompt:
            raise ValueError("Native chat template did not retain the matched input")
        tokens = tok.encode(prompt,add_special_tokens=False)
        longest = max(longest,len(tokens))
        if len(tokens) + OUTPUT_TOKENS > CONTEXT:
            raise ValueError(f"Prompt would be truncated: {row['name']}, {len(tokens)} tokens")
        key = (row["variant"],row["name"])
        jobs[key] = (TokensPrompt(prompt_token_ids=tokens), SamplingParams(
            temperature=0, seed=2021, max_tokens=OUTPUT_TOKENS,
            structured_outputs=StructuredOutputsParams(json=schema(row["ids"]))), row, digest(prompt))
    started = time.monotonic()
    engine = LLM(model=str(weights), dtype="bfloat16", tensor_parallel_size=1,
                 generation_config="vllm", seed=2021, max_model_len=CONTEXT,
                 gpu_memory_utilization=.80, max_num_seqs=8, max_num_batched_tokens=16384,
                 enable_prefix_caching=False, enforce_eager=True,
                 structured_outputs_config={"backend":"xgrammar","disable_any_whitespace":True},
                 disable_log_stats=True)
    load_seconds = time.monotonic()-started

    def generate(keys):
        return engine.generate([jobs[k][0] for k in keys], [jobs[k][1] for k in keys], use_tqdm=False)

    def signature(out):
        sample = out.outputs[0]
        return (list(sample.token_ids), sample.finish_reason, sample.stop_reason)

    probes = []
    probe_stage = raw.get("probe_stage","development")
    projects = {v[2]["project"] for v in jobs.values() if v[2]["stage"] == probe_stage}
    for project in sorted(projects):
        group = [k for k,v in jobs.items() if v[2]["stage"]==probe_stage and v[2]["project"]==project
                 and v[2]["variant"]=="pair24"]
        probes.extend([max(group, key=lambda k: len(jobs[k][0]["prompt_token_ids"])),
                       min(group, key=lambda k: len(jobs[k][0]["prompt_token_ids"]))])
    probe_start = time.monotonic()
    individual = {k:signature(generate([k])[0]) for k in probes}
    batch_order = list(reversed(probes))
    batch = dict(zip(batch_order,map(signature,generate(batch_order)),strict=True))
    batch_repeat = dict(zip(batch_order,map(signature,generate(batch_order)),strict=True))
    checks = [dict(key=k, token_and_finish_match=individual[k]==batch[k],
                   fixed_batch_match=batch[k]==batch_repeat[k], tokens=len(individual[k][0]),
                   solo_finish=individual[k][1], batch_finish=batch[k][1]) for k in probes]
    probe_seconds = time.monotonic()-probe_start
    schedule_parity = all(a["fixed_batch_match"] for a in checks)
    if schedule_parity:
        inference_batch = 8
    else:
        if any(individual[k]!=signature(generate([k])[0]) for k in probes):
            raise RuntimeError("Neither fixed batch nor solo produced repeated exact outputs")
        inference_batch = 1
    root = output/model
    save(root/"runtime.json",dict(model=name,revision=revision,physical_gpu=physical_gpu,settings=raw["settings"],
         vllm=importlib.metadata.version("vllm"), torch=importlib.metadata.version("torch"),
         load_seconds=load_seconds, parity_seconds=probe_seconds, parity=checks,
         inference_batch=inference_batch, longest_prompt_tokens=longest))
    print(model,"parity",sum(x["token_and_finish_match"] for x in checks),"/",len(checks),
          "fixed",sum(x["fixed_batch_match"] for x in checks),"batch",inference_batch,flush=True)

    def stage(tag, widths):
        ordered = [k for k,v in jobs.items() if v[2]["stage"]==tag and k[0] in widths]
        pending = []
        for k in ordered:
            file = root / "answers" / k[0] / (k[1]+".json")
            if file.is_file():
                if read(file)["prompt_hash"] != jobs[k][3]:
                    raise ValueError("Cached prompt does not match")
            else:
                pending.append(k)
        timing_path = root/f"{tag}-timing.json"
        batches = read(timing_path)["batches"] if timing_path.exists() else []
        for offset in range(0,len(pending),inference_batch):
            keys = pending[offset:offset+inference_batch]
            start = time.monotonic()
            answers = generate(keys)
            seconds = time.monotonic()-start
            invalid = 0
            for key,out in zip(keys,answers,strict=True):
                sample = out.outputs[0]
                ids = jobs[key][2]["ids"]
                ranked,exact,missing,ties = parsed_ranking(sample.text,ids)
                invalid += int(not exact)
                save(root / "answers" / key[0] / (key[1]+".json"),dict(answer={"ranking":ranked},exact=exact,missing=missing,rank_ties=ties,
                    usage=dict(input_tokens=len(out.prompt_token_ids),output_tokens=len(sample.token_ids)),
                    text=sample.text, token_ids=list(sample.token_ids), finish=sample.finish_reason,
                    prompt_hash=jobs[key][3]))
            batches.append(dict(keys=keys,seconds=seconds,invalid=invalid))
            save(timing_path,dict(batches=batches))
            print(model,tag,offset+len(keys),"/",len(pending),"batch_seconds",round(seconds,2),
                  "invalid",invalid,flush=True)

    if history_only:
        stage("history", ("pair24",))
        return
    stage("development",WIDTHS)
    subprocess.run([str(CPU_PYTHON), "-B", __file__, "select", "--model", model], check=True)
    winner = read(root/"locked.json")["winner"]["variant"]
    stage("holdout", tuple(dict.fromkeys((winner,"pair24"))))
    subprocess.run([str(CPU_PYTHON), "-B", __file__, "score", "--model", model], check=True)


def score_model(model, final=False):
    from run_sol_paired_rank import MERGES, score
    from run_sol_sweep import cohorts
    from run_sol_width_selection import stats, selection_key
    from score_sol_sweep import load

    root = OUT/model
    cases = [c for c in cohorts() if c["split"]!="history"]
    data, _, _ = load(cases,["24"])
    dev = [c for c in cases if c["split"]=="development"]
    def scored(v,m,stage):
        return stats(score(v,m,stage,data,receipt_path=lambda vr,obs:answer_file(model,vr,obs)))
    if not final:
        table = sorted([scored(v,m,dev) for v in WIDTHS for m in MERGES],key=selection_key)
        winner = {k:table[0][k] for k in ("variant","merge")}
        save(root/"locked.json",dict(development=table,winner=winner))
        print("Selected",model,winner,table[0]["hits_at"],flush=True)
        return
    report = read(root/"locked.json")
    selected = report["winner"]
    held = [c for c in cases if c["split"]=="holdout"]
    report["final"] = scored(selected["variant"],selected["merge"],held)
    report["matched_pair24"] = scored("pair24","tier_percentile_distance",held)
    report["runtime"] = read(root/"runtime.json")
    report["format"] = {}
    for stage in ("development","holdout"):
        batches = read(root/f"{stage}-timing.json")["batches"]
        keys = [k for b in batches for k in b["keys"]]
        replies = [read(answer_file(model,*k)) for k in keys]
        report["format"][stage] = dict(responses=len(replies),invalid=sum(not a["exact"] for a in replies),
                                      finishes={reason:sum(a["finish"]==reason for a in replies)
                                                for reason in sorted({a["finish"] for a in replies})},
                                      missing_candidates=sum(a["missing"] for a in replies),
                                      duplicate_rank_slots=sum(a["rank_ties"] for a in replies),
                                      seconds=sum(b["seconds"] for b in batches))
    save(root/"summary.json",report)
    print("Finished",model,report["final"]["hits_at"],flush=True)


def launch(gpus):
    prepare()
    gpu_rows = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],
                                      text=True).splitlines()
    devices = dict(row.split(", ",1) for row in gpu_rows)
    env = {**os.environ, "VLLM_BATCH_INVARIANT":"1", "VLLM_USE_V2_MODEL_RUNNER":"0",
           "VLLM_ENABLE_V1_MULTIPROCESSING":"0", "HF_HUB_OFFLINE":"1",
           "TOKENIZERS_PARALLELISM":"false", "VLLM_NO_USAGE_STATS":"1", "OMP_NUM_THREADS":"2",
           "VLLM_WORKER_MULTIPROC_METHOD":"spawn", "PYTHONUNBUFFERED":"1"}
    cxx_runtime = GPU_PYTHON.parent.parent / "lib/libstdc++.so.6"
    if cxx_runtime.is_file():
        env["LD_PRELOAD"] = " ".join(filter(None,[str(cxx_runtime),env.get("LD_PRELOAD","")]))
    lock_root = Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    lock_root.mkdir(parents=True,exist_ok=True)
    def start(item):
        model,gpu = item
        uuid = devices[str(gpu)]
        with (lock_root/f"{uuid}.lock").open("a") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with (OUT/f"{model}.log").open("a") as log:
                process = subprocess.run([str(GPU_PYTHON),"-u","-B",__file__,"worker",
                                          "--model",model,"--gpu",str(gpu)],stdout=log,stderr=subprocess.STDOUT,
                                         env={**env,"CUDA_VISIBLE_DEVICES":uuid})
            return model,process.returncode
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(start,x) for x in zip(MODELS,gpus,strict=True)]
        status = dict(f.result() for f in futures)
    save(OUT/"status.json",status)
    if any(status.values()):
        raise SystemExit(f"One or more model workers failed: {status}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("launch","worker","select","score"))
    ap.add_argument("--model",choices=MODELS)
    ap.add_argument("--gpu",type=int)
    ap.add_argument("--history-output",type=Path)
    ap.add_argument("--gpus",type=int,nargs=4,default=[0,1,2,3])
    args = ap.parse_args()
    if args.mode=="launch":
        if len(set(args.gpus))!=len(MODELS):
            ap.error("Use four distinct GPUs")
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            launch(args.gpus)
    elif args.mode=="worker":
        run_model(args.model,args.gpu,output=args.history_output,history_only=args.history_output is not None)
    else:
        score_model(args.model,final=args.mode=="score")


if __name__=="__main__":
    main()
