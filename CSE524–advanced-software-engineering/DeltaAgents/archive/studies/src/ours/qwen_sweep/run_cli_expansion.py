"""Independent Commons CLI benchmark extension using fixed paired ±24 rankings."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import math
import os
from pathlib import Path
import subprocess
import time

from cohort_data import CACHE, HistoricalSource, cli_repository, read, save
from cohort import git, prepare
from acquire import collect
from consensus import agree
from evaluation import labels
from run_full_cohort import MERGE, VARIANT, direct_rows, summary
from run_sol_paired_rank import COMMON, CONFIGS, PREFIX, answer_path, classify_packet, score, window
from run_sol_sweep import COMMIT_PROMPT, RUN, classify, dispatch
from codex_blind import key
from ours.llm_augmentation.semantics import SCHEMAS, validate_response
from run_vllm_paired_rank import FORMAT, GPU_PYTHON, MODELS, OUT, digest, encode

ROOT = CACHE/"commons-cli-expansion"
REPO = cli_repository()
CSV = ROOT/"active-bugs.csv"
JDK = CACHE/"tools/jdk-17.0.12+7"
PROJECT = "commons-cli-expansion"
WIDTH = 24
CASE_IDS = tuple(range(25,41))
PROMPT = COMMON+"\n"+CONFIGS[VARIANT][1]


def job_names(case):
    return [f"{case['post']}-{i:04}" for i in range(0,case["size"],24)]


def configure(case_ids=CASE_IDS, *, output=ROOT):
    with CSV.open(newline="") as stream:
        index = {int(r["bug.id"]):r for r in csv.DictReader(stream)}
    if not REPO.is_dir():
        raise ValueError(f"Missing Apache CLI source checkout: {REPO}")
    plans = []
    exclusions = []
    for number in case_ids:
        bug = index[number]
        uid = bug["revision.id.fixed"]
        pre = bug["revision.id.buggy"]
        layout = None
        for src,test in (("src/main/java","src/test/java"),("src/java","src/test")):
            if (all(git(REPO,"ls-tree",rev,"--",src).strip() for rev in (pre,uid))
                    and git(REPO,"ls-tree",pre,"--",test).strip()):
                layout = (src,test)
                break
        if layout is None:
            exclusions.append(dict(case=number,reason="No shared production layout and parent tests"))
            continue
        case = dict(project=PROJECT,case=f"Cli-{number}",pre=pre,post=uid,ids=[number],
                    java_source=layout[0],java_tests=layout[1])
        plan = prepare(case,REPO)
        if not plan["candidates"]:
            exclusions.append(dict(case=number,reason="No co-located paired operator candidates"))
            continue
        folder = output/"cases"/uid
        next_plan = folder/"plan.json"
        if next_plan.exists() and read(next_plan)!=plan:
            raise ValueError(f"Frozen candidate plan changed: {uid}")
        save(next_plan,plan)
        plans.append(dict(case, date=int(plan["date"]), size=len(plan["candidates"]),path=str(folder)))
    if not plans:
        raise ValueError("No eligible expansion cases")
    plans.sort(key=lambda c:(c["date"],c["post"]))
    frozen = dict(source="Defects4J v3.0.1 Cli active-bugs.csv",metadata_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
                  selected_ids=case_ids, exclusions=exclusions, cases=plans,
                  settings=dict(variant=VARIANT,merge=MERGE,sol="gpt-6.2-sol low",qwen=MODELS["qwen8"]))
    save(output/"cohort.json",frozen)
    print("Frozen",len(plans),"cases,",sum(c["size"] for c in plans),"candidates; excluded",exclusions,flush=True)
    return plans


def measure(cases, workers, *, output=ROOT):
    env_java = str(JDK)
    if not (JDK/"bin/javac").exists():
        raise ValueError(f"Missing pinned JDK: {JDK}")
    os.environ["JAVA_HOME"] = env_java
    start=time.monotonic()
    def task(case,side,repeat):
        folder=Path(case["path"])
        plan=read(folder/"plan.json")
        collect(plan,REPO,side,folder/("repeat" if repeat else "initial"),False)
        return case["case"], side, repeat
    failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(task,c,side,repeat):(c,side,repeat) for c in sorted(cases,key=lambda c:-c["size"])
                 for side in ("pre","post") for repeat in (False,True)}
        for future in as_completed(futures):
            c,side,repeat=futures[future]
            try:
                print("Observation completed",*future.result(),flush=True)
            except Exception as exc:
                stderr=getattr(exc,"stderr",None)
                reason=stderr.decode(errors="replace")[-3000:] if stderr else str(exc)
                failures.append(dict(case=c["case"],side=side,repeat=repeat,error=reason))
                print("Observation failed",c["case"],side,repeat,reason,flush=True)
    save(output/"oracle-timing.json",dict(wall_seconds=time.monotonic()-start,failures=failures))
    for case in cases:
        recover_labels(case)
    if failures:
        raise RuntimeError(f"Oracle incomplete: {len(failures)} observations")
    print("Oracle complete",flush=True)


def recover_labels(case):
    folder=Path(case["path"])
    paths={side:[folder/phase/(side+".json") for phase in ("initial","repeat")]
           for side in ("pre","post")}
    if not all(p.exists() for pair in paths.values() for p in pair):
        return False
    stable={side:agree(*(read(p) for p in pair),side)[0] for side,pair in paths.items()}
    save(folder/"labels.json",labels(stable["pre"],stable["post"]))
    return True


def inputs(cases):
    for c in cases:
        uid=c["post"]
        plan=read(Path(c["path"])/"plan.json")
        root=c["java_source"]
        source=HistoricalSource(REPO,[root])
        _, recorded=source.commit(uid)
        # Defects4J buggy/fixed revisions are used explicitly for the source diff.
        diff, clipped=source.git("diff","--no-ext-diff","--no-textconv","--no-renames",c["pre"],uid,"--",root,limit=24000)
        packet=dict(recorded,production_diff=diff,diff_truncated=clipped)
        save(Path(c["path"])/"evidence.json",packet)
        rows=sorted(plan["candidates"],key=lambda r:key("full-order/"+r["id"]))
        mapped={key("full-alias/"+r["id"])[:10]:r["id"] for r in rows}
        if len(mapped)!=len(rows):
            raise ValueError("Candidate alias collision")
        save(RUN/"mapping"/(uid+".json"),mapped)
        for offset in range(0,len(rows),24):
            cards={}
            blobs={}
            for row in rows[offset:offset+24]:
                file=row["file"]
                windows=[]
                for side,point in (("pre","before_byte"),("post","after_byte")):
                    ref=(c[side],file)
                    if ref not in blobs:
                        blobs[ref]=git(REPO,"show",f"{ref[0]}:{file}")
                    windows.append(window(blobs[ref],row[point],row["original"].encode(),WIDTH))
                before,after=windows
                if [v for _,v in before["lines"]]==[v for _,v in after["lines"]]:
                    before.pop("lines")
                    before["same_text_as_after"]=True
                alias=key("full-alias/"+row["id"])[:10]
                cards[alias]=dict(file=file,function=row["function"],original=row["original"],
                                  replacement=row["replacement"],before=before,after=after)
            save(ROOT/"cards"/f"{uid}-{offset:04}.json",cards)


def prompts(cases, floor=0):
    def intent(c):
        uid=c["post"]
        name=f"commit/{uid}"
        classify(name,COMMIT_PROMPT,read(Path(c["path"])/"evidence.json"),SCHEMAS["commit_intent"],
                 lambda reply:validate_response("commit_intent",reply),timeout=180)
    pending=[c for c in cases if not (RUN/"answers/commit"/(c["post"]+".json")).exists()]
    if pending:
        dispatch(pending,intent,6,floor)
    jobs=[]
    for c in cases:
        uid=c["post"]
        intent=read(RUN/"answers/commit"/(uid+".json"))["answer"]
        for name in job_names(c):
            cards=read(ROOT/"cards"/(name+".json"))
            packet=dict(intent=intent,candidates=cards)
            path=ROOT/"packets"/(name+".json")
            save(path,packet)
            jobs.append(dict(variant=VARIANT,name=name,stage="history",project=PROJECT,
                             system=PROMPT+"\n"+FORMAT,ids=sorted(cards),path=str(path),
                             content_hash=digest(encode(packet))))
    proto=read(OUT/"protocol.json")
    # Use the registered Qwen8B development probes, including both projects, as before.
    probes=[j for j in proto["jobs"] if j["stage"]=="development" and j["variant"]==VARIANT]
    save(ROOT/"protocol.json",dict(proto,widths=[VARIANT],jobs=jobs+probes))
    return jobs


def sol(jobs, floor=0):
    start=time.time()
    pending=[j for j in jobs if not answer_path(VARIANT,j["name"]).exists()]
    prior=ROOT/"sol-timing.json"
    if not pending and prior.exists() and read(prior)["completed"]==len(jobs):
        return
    if pending:
        dispatch(pending,lambda j:classify_packet(VARIANT,j["name"],math.inf,read(Path(j["path"])),
                  CONFIGS[VARIANT][1],floor=floor),8,floor)
    count=sum(answer_path(VARIANT,j["name"]).exists() for j in jobs)
    previous_seconds=read(prior)["seconds"] if prior.exists() else 0
    save(prior,dict(seconds=previous_seconds+time.time()-start,completed=count,expected=len(jobs)))
    if count!=len(jobs):
        raise RuntimeError(f"Sol quota or availability interrupted the run: {count}/{len(jobs)}")


def qwen(gpu, model="qwen8"):
    timing=ROOT/("qwen-timing.json" if model=="qwen8" else f"{model}-timing.json")
    jobs=[j for j in read(ROOT/"protocol.json")["jobs"] if j["stage"]=="history"]
    if (timing.exists() and read(timing)["exit_code"]==0 and all(
            (ROOT/model/"answers/pair24"/(j["name"]+".json")).is_file() for j in jobs)):
        return
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    uuid=dict(row.split(", ",1) for row in rows.splitlines())[str(gpu)]
    locks=Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    locks.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,VLLM_BATCH_INVARIANT="1",VLLM_USE_V2_MODEL_RUNNER="0",VLLM_ENABLE_V1_MULTIPROCESSING="0",
             HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",VLLM_NO_USAGE_STATS="1",
             OMP_NUM_THREADS="2",VLLM_WORKER_MULTIPROC_METHOD="spawn",CUDA_VISIBLE_DEVICES=uuid)
    cpp=GPU_PYTHON.parent.parent/"lib/libstdc++.so.6"
    if cpp.is_file():
        env["LD_PRELOAD"]=" ".join(filter(None,[str(cpp),env.get("LD_PRELOAD","")]))
    runner=Path(__file__).with_name("run_vllm_paired_rank.py")
    start=time.monotonic()
    with (locks/f"{uuid}.lock").open("a") as lease,(ROOT/f"{model}.log").open("a") as log:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        proc=subprocess.run([str(GPU_PYTHON),"-u","-B",str(runner),"worker","--model",model,
                             "--gpu",str(gpu),"--history-output",str(ROOT)],stdout=log,stderr=subprocess.STDOUT,env=env)
    save(timing,dict(seconds=time.monotonic()-start,gpu=gpu,exit_code=proc.returncode))
    proc.check_returncode()


def evaluate(cases, *, requested=None, include_qwen_only=()):
    import numpy as np
    data={}
    baseline=[]
    visible_ids={c["post"] for c in cases}
    for c in (*cases,*include_qwen_only):
        folder=Path(c["path"])
        plan=read(folder/"plan.json")
        truth=read(folder/"labels.json")
        ids=np.asarray([m["id"] for m in plan["candidates"]])
        distance=np.asarray([m["distance"] for m in plan["candidates"]])
        y=np.asarray([(-1 if truth[i]["relevant"] is None else int(truth[i]["relevant"])) for i in ids])
        data[c["post"]]=dict(case=c,ids=ids,distance=distance,y=y)
        order=np.lexsort((ids,distance))
        if c["post"] not in visible_ids:
            continue
        baseline.append(dict(post=c["post"],case=c["case"],project=PROJECT,
                             positive_ranks=(np.flatnonzero(y[order]==1)+1).tolist()))
    report=dict(cohort=len(cases),requested=requested or len(cases),candidates=sum(c["size"] for c in cases),
                unknown=sum(int((x["y"]<0).sum()) for x in data.values()), methods={"distance":summary(baseline)})
    for model,receipt in (("sol",answer_path),("qwen8",lambda v,k:ROOT/"qwen8/answers"/v/(k+".json"))):
        res=score(VARIANT,MERGE,cases,data,receipt_path=receipt)
        timing_path=ROOT/("sol-timing.json" if model=="sol" else "qwen-timing.json")
        timing=read(timing_path) if timing_path.exists() else {}
        report["methods"][model]=dict(summary(direct_rows(res)),usage=res["usage"],timing=timing)
    if include_qwen_only:
        full=score(VARIANT,MERGE,[*cases,*include_qwen_only],data,
                   receipt_path=lambda v,k:ROOT/"qwen8/answers"/v/(k+".json"))
        report["qwen_all_completed"]=dict(summary(direct_rows(full)),usage=full["usage"])
    save(ROOT/"results.json",report)
    print("Expansion complete",report["cohort"],report["candidates"],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-workers",type=int,default=20)
    parser.add_argument("--gpu",type=int,default=0)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--score-complete",action="store_true")
    parser.add_argument("--allow-credits",action="store_true",
                        help="Continue at 0%% included allowance if Codex accepts credit-funded requests.")
    args=parser.parse_args()
    with (ROOT/"run.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.score_complete:
            cases=read(ROOT/"cohort.json")["cases"]
            qwen_complete=[c for c in cases if recover_labels(c)
                           and all((ROOT/"qwen8/answers"/VARIANT/(k+".json")).exists() for k in job_names(c))]
            matched=[c for c in qwen_complete if all(answer_path(VARIANT,k).exists() for k in job_names(c))]
            if not matched:
                raise RuntimeError("No completed, jointly scored commits")
            evaluate(matched,requested=len(cases),include_qwen_only=[c for c in qwen_complete if c not in matched])
            return
        cases=configure()
        inputs(cases)
        if args.prepare:
            return
        # Run the oracle independently. Predictions are blind to both its process and output.
        with ThreadPoolExecutor(max_workers=3) as pool:
            oracle=pool.submit(measure,cases,args.cpu_workers)
            floor=None if args.allow_credits else 0
            jobs=prompts(cases,floor)
            runs=(pool.submit(sol,jobs,floor),pool.submit(qwen,args.gpu))
            for job in (oracle,*runs):
                job.result()
        evaluate(cases)


if __name__=="__main__":
    main()
