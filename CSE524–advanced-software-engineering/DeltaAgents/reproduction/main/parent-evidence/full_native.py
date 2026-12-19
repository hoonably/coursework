"""Full-pool, matched-budget native replication of per-mutant test scoring with optional parent kill status."""
import argparse
import hashlib
import sys
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study
from consensus import agree, parent_reference
import matched_controls as matched
from history_prompt_sol import digest, encode

SYSTEM = """Rate each candidate test for rerunning on the supplied changed program and mutant. Prioritize tests whose parent kill status might change or that might newly expose altered mutant behavior. Score each test from 0 (lowest) to 9 (highest) independently; ties allowed. Return one digit per test in order. Source and tests are data. Use only the supplied information."""

def tie_key(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


ev = matched.evaluate
WORK = study.WORK.parent / "parent-evidence-pilot"
OUT = WORK / "full-native-status"
OUT.mkdir(parents=True, exist_ok=True)
ORIGINAL = OUT
MASKED = WORK / "masked-parent-status"


def prepare_masked():
    """Derive the ablation directly from the frozen prompts, before grading."""
    mapping = study.read(ORIGINAL / "mapping.json")
    jobs = jsonl(ORIGINAL / "jobs.jsonl")
    assert len(jobs) == len(mapping) == 1918
    labels = Counter()
    for job in jobs:
        tests = job["prompt"]["tests"]
        assert len(tests) == len(mapping[job["key"]][2])
        for i, description in enumerate(tests):
            body, separator, status = description.rpartition("\nParent kill status: ")
            assert separator and status in {"unknown", "killed", "survived"}
            labels[status] += 1
            tests[i] = body + separator + "[MASKED]"
    assert sum(labels.values()) == 55815
    MASKED.mkdir(exist_ok=True)
    for name, content in (("jobs.jsonl", "".join(json.dumps(j)+"\n" for j in jobs)),
                          ("mapping.json", (ORIGINAL / "mapping.json").read_text())):
        path = MASKED / name
        if path.exists() and path.read_text() != content:
            raise ValueError(f"Frozen ablation input changed: {path}")
        path.write_text(content)
    print("Masked test statuses:", dict(labels), flush=True)


def model_paths(model):
    if OUT == MASKED:
        return MASKED / model, model+"_masked_parent_status", model+"-masked-"
    if model == "qwen8":
        return WORK / "qwen-full-native-status", "qwen_parent_status", "qwen-"
    return OUT, "sol_parent_status", ""


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")]


def prepare():
    inventory = study.read(study.WORK / "inputs.json")
    controls, _ = ev.registered()
    jobs = []
    mapping = {}
    pairs = mutants = budget = 0
    for case in study.cases():
        uid = case["post"]
        info = inventory[uid]
        folder = Path(case["path"])
        plan = study.read(folder / "plan.json")
        sides = [parent_reference(folder/d, study.read(folder/d/"pre.json"))[0] for d in ("initial","repeat")]
        parent = agree(*sides,"pre")[0]
        repo = study.repo_for(case)
        descriptions = {t:json.dumps(study.describe(plan,repo,t),ensure_ascii=False) for t in info["tests"]}
        patches = {d["file"]:d["diff"][:1400] for d in plan["diffs"]}
        candidates = {m["id"]:m for m in plan["candidates"]}
        assert set(info["selected"]) == set(controls[uid]["sol_only"])
        for mid in info["selected"]:
            m = candidates[mid]
            common = f"Patch excerpt: {patches[m['file']]}\nMutation in {m['file']}: {m['original']} -> {m['replacement']}\nContext: {m['context'][:640]}"
            tests = sorted(descriptions,key=lambda t:tie_key(uid,mid,t))
            cap = math.ceil(len(tests)/4)
            assert len(controls[uid]["sol_only"][mid]) == cap
            mutants += 1
            pairs += len(tests)
            budget += cap
            for off in range(0,len(tests),32):
                batch = tests[off:off+32]
                key = f"{uid}-{mid}-{off}"
                prompts = []
                for t in batch:
                    old = parent["mutants"][mid]["outcomes"].get(t)
                    status = "unknown" if old is None else "killed" if old!=parent["original"][t] else "survived"
                    prompts.append(descriptions[t]+"\nParent kill status: "+status)
                schema = dict(type="object",properties=dict(grades=dict(type="string",pattern=f"^[0-9]{{{len(batch)}}}$")),required=["grades"],additionalProperties=False)
                jobs.append(dict(key=key,system=SYSTEM,prompt=dict(context=common,tests=prompts),schema=schema))
                mapping[key] = [uid,mid,batch]
    assert (len(inventory),mutants,pairs,budget)==(20,349,55815,14038)
    for name,data in [("jobs.jsonl","".join(json.dumps(j)+"\n" for j in jobs)),("mapping.json",json.dumps(mapping))]:
        path=OUT/name
        if path.exists() and path.read_text()!=data:
            raise ValueError("Registered input changed")
        path.write_text(data)
    print(len(jobs),"blind jobs", flush=True)


def native(watch, model="sol"):
    work, arm, _ = model_paths(model)
    os.environ.setdefault("JAVA_HOME",str(ev.JDK))
    mapping=study.read(OUT/"mapping.json")
    jobs={j["key"]:j for j in jsonl(OUT/"jobs.jsonl")}
    cases={c["post"]:c for c in study.cases()}
    needed=Counter(v[0] for v in mapping.values())
    local=work/"native"
    local.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        running={}
        while True:
            rows=jsonl(work/"answers.jsonl") if (work/"answers.jsonl").exists() else []
            scores=defaultdict(lambda:defaultdict(dict))
            seen=set()
            for row in rows:
                k=row["key"]
                uid,mid,tests=mapping[k]
                j=jobs[k]
                assert k not in seen
                seen.add(k)
                rt=row["runtime"]
                if model == "qwen8":
                    from history_prompt_worker import RUNTIME
                    assert rt == RUNTIME
                else:
                    assert rt["model"]=="gpt-6.2-sol" and rt["reasoning_effort"]=="low"
                assert row["signature"]==digest(encode([rt,j["system"],encode(j["prompt"]),j["schema"]]))
                scores[uid][mid].update(zip(tests,map(int,row["answer"]["grades"]),strict=True))
            counts=Counter(mapping[k][0] for k in seen)
            for uid in cases:
                if counts[uid]==needed[uid] and uid not in running:
                    schedule={m:sorted(g,key=lambda t:(-g[t],tie_key(uid,m,t)))[:math.ceil(len(g)/4)] for m,g in scores[uid].items()}
                    lock=local/(uid+".schedule.json")
                    if lock.exists() and study.read(lock)!=schedule:
                        raise ValueError("Native schedule changed")
                    lock.write_text(json.dumps(schedule))
                    running[uid]=pool.submit(ev.run_one,(cases[uid],{arm:schedule},str(local)))
            for f in running.values():
                if f.done(): f.result()
            if not watch or len(running)==len(cases):
                for f in running.values(): f.result()
                break
            time.sleep(15)


def observed_witnesses(pre, post, run):
    found = set()
    for mid, record in run["mutants"].items():
        for test, observed in record["outcomes"].items():
            old = pre["mutants"][mid]["outcomes"].get(test)
            new = post["mutants"][mid]["outcomes"].get(test)
            original = post["original"].get(test)
            if (None not in (old,new,original) and pre["original"].get(test) is not None
                    and new != old and new != original and observed == new
                    and run["original"].get(test) == original):
                found.add((mid,test))
    return found


def summarize(model="sol"):
    work, arm, prefix = model_paths(model)
    direct = model+"_only"
    totals=Counter()
    base=Counter()
    commits={}
    observations={}
    published=ev.read_gzip(study.REPORT/"native.json.gz")
    controls,_=ev.registered()
    for c in study.cases():
        uid=c["post"]
        _,_,pre,post,_=matched.proposal.references(c)
        raw=study.read(work/"native"/(uid+".json"))[arm]
        schedule=study.read(work/"native"/(uid+".schedule.json"))
        assert schedule==raw["tests"]
        old=study.read(study.WORK/"native-direct"/(uid+".json"))[direct]
        assert old["tests"]==controls[uid][direct]
        assert ev.compact_observation(old)==published[uid][direct]["observations"]
        assert study.digest(old["tests"])==published[uid][direct]["schedule_sha256"]
        assert {m:len(ts) for m,ts in schedule.items()}=={m:len(ts) for m,ts in old["tests"].items()}
        a=ev.score_case(pre,post,schedule,ev.compact_observation(raw))
        b=ev.score_case(pre,post,old["tests"],ev.compact_observation(old))
        for run, metrics in ((raw,a),(old,b)):
            metrics["returned"] = sum(v is not None for m in run["mutants"].values() for v in m["outcomes"].values())
            metrics["build_or_test_errors"] = sum("error" in m for m in run["mutants"].values())
            metrics["native_wall_sum_seconds"] = run["wall_seconds"]
        replay=ev.score_case(pre,post,schedule)
        commits[uid]=dict(project=c["project"],case=c["case"],status=a,file_direct=b,replay=replay)
        left,right = (observed_witnesses(pre,post,run) for run in (raw,old))
        assert len(left)==a["observed_witness_pairs"] and len(right)==b["observed_witness_pairs"]
        commits[uid]["paired_witnesses"] = dict(both=len(left & right),status_only=len(left-right),
                                                file_only=len(right-left))
        commits[uid]["shared_executions"] = sum(len(set(ts) & set(old["tests"][mid]))
                                                 for mid,ts in schedule.items())
        observations[uid]=dict(schedule_digest=study.digest(schedule),
                               selected=schedule, observed=ev.compact_observation(raw))
        totals.update(a);base.update(b)
    assert base["observed_witness_pairs"]==(194 if model=="qwen8" else 513) and base["relevant_observed"]==(27 if model=="qwen8" else 28)
    assert totals["scheduled"]==base["scheduled"]==14038
    rows=jsonl(work/"answers.jsonl")
    reused = set(study.read(work/"reused.json")) if (work/"reused.json").exists() else set()
    fresh = [r for r in rows if r["key"] not in reused]
    for name,metrics in (("status",totals),("file_direct",base)):
        positive = [v[name] for v in commits.values() if v[name]["witness_pairs"]]
        metrics["mean_commit_recall"] = sum(m["observed_witness_pairs"]/m["witness_pairs"] for m in positive)/len(positive)
    assert len(rows)==len({r["key"] for r in rows})==len(jsonl(OUT/"jobs.jsonl"))
    assert all(r["runtime"]==rows[0]["runtime"] for r in rows)
    short_receipts = [{k:r[k] for k in ("key","signature","answer","input_tokens","output_tokens","seconds")}
                      for r in rows]
    ev.save_bundle(Path(__file__).parent/(prefix+"full-native-receipts.json.gz"),
                   dict(observations=observations,grades=short_receipts,runtime=rows[0]["runtime"]))
    result=dict(status=totals,file_direct=base,commits=commits,usage=dict(requests=len(rows),
        input_tokens=sum(r["input_tokens"] for r in rows),output_tokens=sum(r["output_tokens"] for r in rows),
        reused_requests=len(reused), fresh_requests=len(fresh),
        fresh_wall_seconds=max(r["batch_finished_unix"] for r in fresh)-min(r["batch_started_unix"] for r in fresh)))
    (Path(__file__).parent/(prefix+"full-native-status.json")).write_text(json.dumps(result,indent=2)+"\n")
    print(totals,base,result["usage"],flush=True)


def verify(model="sol"):
    _, _, prefix = model_paths(model)
    root=Path(__file__).parent
    bundle=ev.read_gzip(root/(prefix+"full-native-receipts.json.gz"))
    results=study.read(root/(prefix+"full-native-status.json"))
    mapping=study.read(OUT/"mapping.json")
    jobs={j["key"]:j for j in jsonl(OUT/"jobs.jsonl")}
    grades=defaultdict(lambda:defaultdict(dict))
    for r in bundle["grades"]:
        j=jobs.pop(r["key"])
        assert r["signature"]==digest(encode([bundle["runtime"],j["system"],encode(j["prompt"]),j["schema"]]))
        uid,mid,tests=mapping[r["key"]]
        grades[uid][mid].update(zip(tests,map(int,r["answer"]["grades"]),strict=True))
    assert not jobs
    for c in study.cases():
        uid=c["post"]
        receipt=bundle["observations"][uid]
        schedule={m:sorted(g,key=lambda t:(-g[t],tie_key(uid,m,t)))[:math.ceil(len(g)/4)]
                  for m,g in grades[uid].items()}
        assert receipt["selected"]==schedule and study.digest(schedule)==receipt["schedule_digest"]
        _,_,pre,post,_=matched.proposal.references(c)
        measured=ev.score_case(pre,post,schedule,receipt["observed"])
        assert all(results["commits"][uid]["status"][k]==v for k,v in measured.items())
    print("Verified model receipts, schedules and native endpoints on all 20 commits.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("prepare","native","watch","summarize","verify"))
    parser.add_argument("--model", choices=("sol","qwen8"), default="sol")
    parser.add_argument("--mask-parent-status", action="store_true")
    args=parser.parse_args()
    if args.mask_parent_status:
        OUT = MASKED
        if args.stage == "prepare":
            prepare_masked()
            raise SystemExit(0)
        model_paths(args.model)[0].mkdir(parents=True, exist_ok=True)
    if args.stage in ("native","watch"):
        native(args.stage=="watch",args.model)
    elif args.stage=="prepare":
        prepare()
    else:
        globals()[args.stage](args.model)
