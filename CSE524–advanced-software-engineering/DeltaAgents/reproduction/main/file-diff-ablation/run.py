"""Mask only the diff in the registered file-order experiment; grade and execute."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import importlib.util
spec = importlib.util.spec_from_file_location("reserve_evaluate", ROOT / "reproduction/main/project-20/test-reserve/evaluate.py")
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)

OUT = study.WORK.parent / "file-diff-ablation-20"
OUT.mkdir(exist_ok=True)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare():
    jobs = rows(study.WORK / "jobs.jsonl")
    registration = study.read(study.WORK / "registration.json")
    assert len(jobs) == 171
    for job in jobs:
        assert job["prompt"]["patch"]
        job["prompt"]["patch"] = ""
    path = OUT / "jobs.jsonl"
    content = "".join(json.dumps(j, ensure_ascii=False, sort_keys=True)+"\n" for j in jobs)
    if path.exists() and path.read_text() != content:
        raise RuntimeError("A different ablation queue already exists")
    path.write_text(content)
    study.save(OUT / "protocol.json", dict(original=registration["jobs_sha256"], masked=study.digest(jobs),
        change="Set patch to empty string; keep system, file, test descriptions, ordering and tie-break unchanged.",
        sol_workers=8, qwen_batch_size=8, qwen_gpus=[0,1], timing="first batch start to last batch finish"))


def evaluate(model, *, verify=False):
    published = Path(__file__).resolve().parent
    bundle_path = published / (model+"-receipts.json.gz")
    archive = ev.read_gzip(bundle_path) if verify else None
    info = study.read(study.WORK / "inputs.json")
    jobs = {r["key"]:r for r in rows(OUT / "jobs.jsonl")}
    receipts = archive["grades"] if verify else rows(OUT / (model+".jsonl"))
    assert {r["key"] for r in receipts} == set(jobs) and len(receipts)==len(jobs)
    grades = {}
    runtime = ev.read_gzip(study.REPORT / "model-grades.json.gz")[model]["runtime"]
    for r in receipts:
        j = jobs[r["key"]]
        assert r["runtime"] == runtime
        prompt = json.dumps(j["prompt"],sort_keys=True,ensure_ascii=False,separators=(",",":"))
        assert study.digest([runtime,j["system"],prompt,j["schema"]]) == r["signature"]
        g = r["answer"]["grades"]
        assert re.fullmatch(j["schema"]["properties"]["grades"]["pattern"],g)
        grades[r["key"]]=list(map(int,g))
    schedules={}; hist=Counter(); flat=0
    for uid, inv in info.items():
        scores={}
        for tag,(file,tests) in inv["jobs"].items():
            scores.setdefault(file,{}).update(zip(tests,grades[tag],strict=True))
        for values in scores.values():
            hist.update(values.values())
            flat+=int(len(set(values.values()))==1)
        schedules[uid]={mid:study.ordered_tests(inv["tests"],scores[file])[:math.ceil(len(inv["tests"])/4)]
                        for mid,file in inv["selected"].items()}
    assert sum(len(set(ts)) for s in schedules.values() for ts in s.values())==14038
    study.save(OUT/(model+"-schedule.json"),schedules)
    arm=model+"_masked"
    folder=OUT/(model+"-native")
    folder.mkdir(exist_ok=True)
    os.environ.setdefault("JAVA_HOME",str(ev.JDK))
    tasks=[(c,{arm:schedules[c["post"]]},str(folder)) for c in study.cases()]
    if not verify:
        with ProcessPoolExecutor(max_workers=8) as pool:
            list(pool.map(ev.run_one,tasks))
    observations = {}
    commits={}; total=Counter()
    for c in study.cases():
        uid=c["post"]
        schedule=schedules[uid]
        if verify:
            observation = archive["native"][uid]
        else:
            run = study.read(folder/(uid+".json"))[arm]
            assert run["tests"] == schedule
            observation = dict(schedule_sha256=study.digest(schedule),
                               observed=ev.compact_observation(run), seconds=run["wall_seconds"])
        assert observation["schedule_sha256"] == study.digest(schedule)
        observations[uid] = observation
        _,_,pre,post,_=ev.references(c)
        result=ev.score_case(pre,post,schedule,observation["observed"])
        assert result==ev.score_case(pre,post,schedule)
        result["native_seconds"]=observation["seconds"]
        total.update(result)
        commits[uid]=dict(project=c["project"],case=c["case"],**result)
    relevant=[v for v in commits.values() if v["witness_pairs"]]
    usage={k:sum(r[k] for r in receipts) for k in ("input_tokens","output_tokens")}
    usage["wall_span_seconds"]=max(r["batch_finished_unix"] for r in receipts)-min(r["batch_started_unix"] for r in receipts)
    usage["retry_attempts"]=sum(r.get("retry_count", max(0,len(r.get("attempts",[]))-1)) for r in receipts)
    usage["requests"]=len(receipts)
    result=dict(totals=total,macro=sum(v["observed_witness_pairs"]/v["witness_pairs"] for v in relevant)/len(relevant),
                excluding_cut=sum(v["observed_witness_pairs"] for v in commits.values() if not(v["project"]=="coreutils-18" and str(v["case"])=="12")),
                hist=hist, flat_files=flat, commits=commits, usage=usage)
    result_path = published / (model+"-result.json")
    if verify:
        assert json.loads(json.dumps(result)) == study.read(result_path)
    else:
        keys = ("key", "runtime", "signature", "answer", "input_tokens", "output_tokens",
                "batch_started_unix", "batch_finished_unix")
        grades = [dict({k:r[k] for k in keys}, retry_count=max(0,len(r.get("attempts",[]))-1))
                  for r in receipts]
        ev.save_bundle(bundle_path, dict(grades=grades,native=observations))
        study.save(result_path,result)
    print(total,usage,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["prepare","qwen8","sol"])
    ap.add_argument("--verify", action="store_true", help="Replay the published grades and native observations on CPU")
    a=ap.parse_args()
    if a.action=="prepare":prepare()
    else:evaluate(a.action, verify=a.verify)
