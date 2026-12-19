"""Shared local GPU queue. Stateless cases may run in parallel; feedback follows project time."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from datetime import datetime, timezone
import fcntl
import multiprocessing
import os
from pathlib import Path
import subprocess
import time

from acquire import WORK, case_dir, envelope, lock, read_stage, version
from cohort import PROJECTS, cohort, digest, load, prepare, repository, save
from filtering import execute, filter_plans, observations
from selection import MODEL, REVISION, Model, history_vectors, neural, static


def stamp():
    return datetime.now(timezone.utc).isoformat()


def initialise(devices,batch):
    global agent, hardware, lease
    index = devices.get()
    details = subprocess.check_output(["nvidia-smi","-i",str(index),"--query-gpu=uuid,name",
                                       "--format=csv,noheader"],text=True)
    uuid,name = [x.strip() for x in next(csv.reader([details.strip()]))]
    leases = Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"aero/gpu-locks"
    leases.mkdir(parents=True,exist_ok=True)
    lease = (leases/(uuid+".lock")).open("a")
    fcntl.flock(lease,fcntl.LOCK_EX)
    while True:
        procs = subprocess.check_output(["nvidia-smi","-i",str(index),"--query-compute-apps=process_name",
                                         "--format=csv,noheader"],text=True).splitlines()
        if not any(p.strip() and not __import__("re").fullmatch(r"GPU\d+",p.strip()) for p in procs):
            break
        time.sleep(10)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    start = time.monotonic()
    agent = Model("cuda:0",batch)
    hardware = {"index":index,"uuid":uuid,"name":name,"model":MODEL,"revision":REVISION,
                "batch":batch,"torch":str(agent.torch.__version__),
                "transformers":__import__("transformers").__version__,"load_seconds":time.monotonic()-start}
    save(WORK/"run"/f"gpu-{index}.json",{**hardware,"ready":stamp()})


def states(plan, batch):
    folder = case_dir(plan)
    return {"parent_digest":digest((folder/"pre.json").read_bytes()),"batch":batch,
            "code":version("campaign.py","selection.py","filtering.py"),"plan":envelope(plan,"model")["plan"]}


def valid(path, state, past=None):
    if not path.exists():
        return False
    data = load(path)
    return data.get("state")==state and (past is None or data.get("previous")==past)


def execute_task(task, plan, previous, state):
    folder = case_dir(plan)
    with lock(folder/(task+".lock")):
        t = time.monotonic()
        started = stamp()
        pre = read_stage(folder,plan,"pre")
        vectors = history_vectors(pre)
        base = {"state":state,"parent_digest":state["parent_digest"],"hardware":hardware,"started":started}
        if task=="model":
            t0 = time.monotonic()
            choices = static(plan,vectors)
            save(folder/"static.json",{**base,"identity":envelope(plan,"static"),"selections":choices,
                                       "wall_seconds":time.monotonic()-t0})
            payload = neural(plan,vectors,agent)
            save(folder/"model.json",{**base,**payload,"identity":envelope(plan,"model"),
                                       "ended":stamp(),"wall_seconds":time.monotonic()-t})
        else:
            repo = CACHE_REPOS.get(plan["project"])
            if repo is None:
                repo = repository(plan["project"])
                CACHE_REPOS[plan["project"]] = repo
            memory = (previous or [])[-3:]
            if task=="online":
                receipt = live_flow(plan,folder,repo,memory,True)
                save(folder/"online.json",{**base,**receipt,"previous":previous,"ended":stamp()})
            else:
                online = load(folder/"online.json")
                selected = online["selected"]
                decisions, logs = filter_plans(plan,repo,pre,vectors,selected,[],agent,modes=("filter_no_history",))
                decisions.pop("full_pipeline")
                save(folder/"control-decisions.json",{**base,"selected":selected,"test_plans":decisions,"filtering":logs})
                reruns = execute(plan,repo,decisions)
                plain = live_flow(plan,folder,repo,[],False)
                save(folder/"controls.json",{**base,"runs":reruns,"plain":plain,
                                            "ended":stamp(),"wall_seconds":time.monotonic()-t})
    return task,plan["case"],time.monotonic()-t


def live_flow(registered, folder, repo, memory, with_history):
    # Wall time includes source context, ranking, test filtering and native execution.
    # The parent history is an input; its acquisition is timed separately.
    t = time.monotonic()
    case = next(c for c in cohort(registered["project"]) if c["post"]==registered["post"])
    plan = prepare(case,repo)
    if plan!=registered:
        raise RuntimeError("Regenerated candidates differ from the registered pool")
    history = read_stage(folder,plan,"pre")
    vectors = history_vectors(history)
    setup = time.monotonic()-t
    mode = "rolling_groups" if with_history else "no_history"
    selection = neural(plan,vectors,agent,memory if with_history else None,modes=(mode,))
    selected = selection["selections"][mode]
    arm = "full_pipeline" if with_history else "filter_no_history"
    decisions, logs = filter_plans(plan,repo,history,vectors,selected,memory,agent,modes=(arm,))
    persist = {"selected":selected,"rolling":selection,"test_plans":{arm:decisions[arm]},"filtering":logs}
    output = "decisions.json" if with_history else "plain-decisions.json"
    save(folder/output,persist)
    measured = execute(plan,repo,{arm:decisions[arm]})
    result = {"context_seconds":setup,"runs":measured,"selected":selected}
    if with_history:
        evidence = observations(plan,history,measured[arm])
        feedback = agent.feedback(evidence)
        result["feedback"] = feedback
        result["memory"] = {"post":plan["post"],"date":int(plan["date"]),"summary":feedback["summary"],
                            "observed_mutants":len(evidence),"observed_pairs":sum(r["observed"] for r in evidence),
                            "witness_pairs":sum(r["confirmed_witnesses"] for r in evidence)}
    result["wall_seconds"] = time.monotonic()-t
    return result


CACHE_REPOS = {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus",default="0",help="Comma-separated physical GPU indices")
    p.add_argument("--batch",type=int,default=8)
    args = p.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]
    if len(set(gpus))!=len(gpus) or args.batch<1:
        p.error("Specify distinct GPUs and a positive batch")
    plans = [load(case_dir(c)/"plan.json") for project in PROJECTS for c in cohort(project)]
    plans.sort(key=lambda p:(int(p["date"]),p["post"]))
    root = WORK/"run"
    root.mkdir(exist_ok=True,parents=True)
    started = stamp()
    print(f"{started} starting {len(plans)} cases on {gpus}",flush=True)
    context = multiprocessing.get_context("spawn")
    devices = context.Queue()
    for gpu in gpus:
        devices.put(gpu)
    running,done,failed,memories,stage_states = {},set(),{}, {},{}
    with ProcessPoolExecutor(len(gpus),mp_context=context,initializer=initialise,initargs=(devices,args.batch)) as pool:
        while len(done)<3*len(plans):
            for task in ("online","model","controls"):
                for plan in plans:
                    post = plan["post"]
                    key = (task,post)
                    if key in done or key in failed or key in running.values():
                        continue
                    folder = case_dir(plan)
                    if not (folder/"pre.json").exists():
                        continue
                    if post not in stage_states:
                        stage_states[post] = states(plan,args.batch)
                    state = stage_states[post]
                    past = None
                    if task=="online":
                        earlier = [r["post"] for r in plans if r["project"]==plan["project"] and int(r["date"])<int(plan["date"])]
                        if ("model",post) not in done or any(k not in memories for k in earlier):
                            continue
                        past = [memories[k] for k in earlier]
                    if task=="controls" and ("online",post) not in done:
                        continue
                    path = folder/(task+".json")
                    if valid(path,state,past):
                        done.add(key)
                        if task=="online":
                            memories[post] = load(path)["memory"]
                    elif len(running)<len(gpus):
                        running[pool.submit(execute_task,task,plan,past,state)] = key
            if running:
                finished,_ = wait(running,timeout=10,return_when=FIRST_COMPLETED)
                for job in finished:
                    key = running.pop(job)
                    try:
                        task,case,elapsed = job.result()
                    except Exception as exc:
                        failed[key]=repr(exc)
                        print(f"{stamp()} FAILED {key}: {exc!r}",flush=True)
                    else:
                        done.add(key)
                        if task=="online":
                            plan = next(p for p in plans if p["post"]==key[1])
                            memories[key[1]] = load(case_dir(plan)/"online.json")["memory"]
                        print(f"{stamp()} {task} {case} {elapsed:.1f}s",flush=True)
            elif len(done)<3*len(plans):
                if failed or ((root/"acquisition-ended").exists() and any(not (case_dir(p)/"pre.json").exists() for p in plans)):
                    break
                time.sleep(2)
    receipt = {"started":started,"ended":stamp(),"expected":3*len(plans),"completed":len(done),
               "failed":[[list(key),v] for key,v in failed.items()],"gpus":gpus,"batch":args.batch}
    save(root/"campaign.json",receipt)
    if len(done)!=3*len(plans):
        raise SystemExit(f"Incomplete campaign: {receipt}")


if __name__=="__main__":
    main()
