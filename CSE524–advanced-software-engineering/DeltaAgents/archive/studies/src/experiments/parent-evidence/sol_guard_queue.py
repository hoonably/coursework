"""Resume isolated GPT-6.2 Sol (Low) file comparisons, then execute the matched arm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import qwen_choice as choice
import interface_prior
import pristine_delta
import witness_guard
import guarded_rounds
import local_transfer
from paired_review import full,fusion

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=full.WORK/"sol-choice-letters"


def file_decisions(workers):
    jobs=choice.read(choice.OUT/"jobs.json")
    if not jobs: raise ValueError("Missing frozen choice prompts")
    OUT.mkdir(exist_ok=True)
    out=OUT/"answers.jsonl"; task=OUT/"jobs.jsonl"
    rows=[]
    for i,j in enumerate(jobs):
        schema=dict(type="object",properties=dict(choice=dict(type="string",enum=list("ABCD"[:len(j["candidates"])]))),
                    required=["choice"],additionalProperties=False)
        rows.append(dict(key=str(i),system=choice.SYSTEM,prompt=j["prompt"],schema=schema))
    content="".join(json.dumps(j)+"\n" for j in rows)
    if task.exists() and task.read_text()!=content: raise ValueError("Frozen Sol prompts changed")
    task.write_text(content)
    runner=ROOT/"src/ours/qwen_sweep/history_prompt_sol.py"
    for delay in (0,30,90,180,300,600,900):
        if delay: time.sleep(delay)
        if out.exists() and len(full.jsonl(out))==len(rows): break
        run=subprocess.run([sys.executable,str(runner),"--input",str(task),"--output",str(out),
                            "--workers",str(workers),"--timeout","360"],cwd=ROOT)
        if not run.returncode: break
    if not out.exists() or len(full.jsonl(out))!=len(rows): raise RuntimeError("Sol file decisions incomplete")


def main(anchor,workers,method):
    os.environ.setdefault("JAVA_HOME",str(full.ev.JDK))
    file_decisions(workers)
    if anchor=="interface":
        fusion.OUT=full.WORK/"interface-prior-sol"
        fusion.OUT.mkdir(exist_ok=True)
        interface_prior.prepare(pristine_delta.public_order("sol"))
        fusion.run()
        fusion.score(result_stem="sol-interface-prior")
    else:
        for controls in (False,True):
            fusion.OUT=full.WORK/"pristine-delta-sol"
            if controls: fusion.OUT=fusion.OUT/"controls"
            fusion.OUT.mkdir(parents=True,exist_ok=True)
            pristine_delta.orders("sol",controls)
            fusion.run()
            fusion.score(result_stem="sol-pristine-delta"+("-controls" if controls else ""))
    if method=="static":
        return
    if method=="three-round":
        for candidate in ("pristine","file","individual","text"):
            guarded_rounds.run("sol",candidate)
        return
    order=[anchor] if anchor=="interface" else ["pristine","file","individual","text"]
    for candidate in order:
        witness_guard.run("sol",candidate)
        if method in ("transfer","transition"):
            local_transfer.run("sol",candidate,transition=method=="transition")
    if anchor=="pristine" and method in ("transfer","transition"):
        local_transfer.run("sol","deferred",transition=method=="transition")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("anchor",choices=("interface","pristine"))
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--method",choices=("static","guard","three-round","transfer","transition"),required=True)
    args=ap.parse_args()
    main(args.anchor,args.workers,args.method)
