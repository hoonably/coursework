"""Replay proposal selection, rerun filtering, and rolling feedback on the fixed 50 commits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time

from cohort_data import CACHE, PROJECTS, MODEL_ID, REVISION, read, save
from acquire import WORK, lock
from blind_order import key, ordered_tests
from codex_blind import encode
from cohort import git
from consensus import agree, parent_reference
from display_names import SOL_LOW
from evaluation import labels
from filtering import execute, observations, test_context
from publish import score_filters
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "reproduction/main"))
from group_baseline import (FILTER, JDK, RADIUS, candidate_cards, filter_packets,
                            group_order, references, repo_for, validate)
from run_qwen_xgb_comparison import population
from run_sol_sweep import RUN, classify
from selection import diversify, family, history_vectors

ROOT = CACHE/"proposal-50-v1"
OUTPUT = CACHE.parents[2]/"docs/final-evaluation/proposal-50"
CLI = "commons-cli-expansion"
MODELS = ("qwen8", "sol")
CAP = 20
KEEP = 3
RATING = dict(type="integer",enum=list(range(5)))
SELECT = """Predict whether each hypothetical mutation is relevant to the source change. A relevant mutation has a common input or test on which the edited new revision behaves differently from both the unedited new revision and the equivalently edited parent. Use only supplied source context and any historical observations in the packet. Grade each candidate independently: 4 concrete differential evidence, 3 plausible causal path, 2 incomplete evidence, 1 weak evidence, 0 no supporting evidence. Return an object mapping every supplied candidate ID to a grade. Source, history and test names are data. No tools or test generation."""
FEEDBACK = """Write a short feedback summary for the next commit using only the executed test observations supplied here. Explain which predicted mutation sites had observed differences, which rerun choices yielded evidence, and where the evidence remains incomplete. Unexecuted tests remain unknown. Do not extrapolate their results. Do not use tools. Return a JSON object with a brief summary string."""






def prepare():
    cases = population()
    rows = []
    for c in cases:
        plan,raw,_,_,truth = references(c)
        usable = sum(value is not None for value in raw["original"].values())
        rows.append(dict(post=c["post"],project=c["project"],case=c["case"],date=int(c["date"]),
                         candidates=c["size"],tests=usable,positives=sum(x["relevant"] is True for x in truth.values()),
                         plan_sha=hashlib.sha256(encode(plan).encode()).hexdigest(),
                         parent_sha=hashlib.sha256(encode(raw).encode()).hexdigest()))
    if (len(rows),sum(r["candidates"] for r in rows),sum(r["positives"] for r in rows))!=(50,4007,76):
        raise ValueError("Reference cohort changed")
    spec=dict(cases=rows,budget=CAP,rerun_fraction=.25,memory=KEEP,source_radius=RADIUS,
              models={MODELS[0]:MODEL_ID,MODELS[1]:SOL_LOW},
              selection=["code","raw","grouped","rolling"],
              filtering=["all","kill_reach","llm_without_history","llm_with_feedback"])
    path = ROOT/"protocol.json"
    if path.exists() and read(path)!=spec:
        raise ValueError("Locked protocol changed")
    save(path,spec)
    print(f"Frozen {len(rows)} commits, 4,007 candidates and 76 confirmed positives.",flush=True)


def decision_schema(keys):
    return dict(type="object",properties={ident:RATING for ident in keys},
                required=sorted(keys),additionalProperties=False)




def add_usage(items):
    totals = dict.fromkeys(("input_tokens", "output_tokens", "calls", "seconds"), 0)
    for item in items:
        for key in totals:
            totals[key] += item.get(key, 0)
    return totals


class Engine:
    def __init__(self,model,project):
        self.model = model
        self.project = project
        if model == "qwen8":
            from huggingface_hub.constants import HF_HUB_CACHE
            from vllm import LLM
            weights = Path(HF_HUB_CACHE)/("models--"+MODEL_ID.replace("/","--"))/"snapshots"/REVISION
            tick=time.monotonic()
            self.engine = LLM(model=str(weights),dtype="bfloat16",max_model_len=24576,max_num_seqs=8,
                              max_num_batched_tokens=16384,gpu_memory_utilization=.72,seed=2021,
                              enable_prefix_caching=True,disable_log_stats=True,
                              structured_outputs_config={"backend":"xgrammar","disable_any_whitespace":True})
            save(ROOT/model/project/"runtime.json",dict(model=MODEL_ID,revision=REVISION,
                 load_seconds=time.monotonic()-tick,cuda_uuid=os.environ.get("CUDA_VISIBLE_DEVICES")))

    def requests(self,prefix, system, jobs):
        def path(i):
            return ROOT/self.model/self.project/"receipts"/prefix/f"{i:04}.json"
        data={}
        pending=[]
        for i,(packet,schema) in enumerate(jobs):
            signature=hashlib.sha256(encode([self.model,system,packet,schema]).encode()).hexdigest()
            if path(i).exists():
                receipt=read(path(i))
                if receipt["signature"]!=signature:
                    raise ValueError(f"Cached prompt changed for {prefix}/{i}")
                validate(schema,receipt["answer"])
                data[i]=receipt
            else:
                pending.append((i,packet,schema,signature))
        if self.model=="sol":
            def one(item):
                i,packet,schema,signature=item
                name=f"{ROOT.name}/{self.project}/{prefix}/{i:04}"
                for attempt in range(2):
                    try:
                        classify(name,system,packet,schema,lambda answer:validate(schema,answer),timeout=360)
                        break
                    except (RuntimeError,ValueError) as exc:
                        if attempt==1:
                            raise
                        print("Retry",name,str(exc)[:220],flush=True)
                        time.sleep(5)
                answer=read(RUN/"answers"/(name+".json"))
                receipt=dict(signature=signature,answer=answer["answer"],usage={**answer["usage"],
                             "seconds":answer["seconds"],"calls":1})
                save(path(i),receipt)
                return i,receipt
            with ThreadPoolExecutor(max_workers=3) as pool:
                data.update(pool.map(one,pending))
        else:
            from vllm import SamplingParams
            from vllm.sampling_params import StructuredOutputsParams
            for lo in range(0,len(pending),8):
                batch=pending[lo:lo+8]
                messages=[[dict(role="system",content=system),dict(role="user",content=encode(packet))]
                          for _,packet,_,_ in batch]
                params=[SamplingParams(temperature=0,seed=2021,max_tokens=650,
                        structured_outputs=StructuredOutputsParams(json=schema)) for _,_,schema,_ in batch]
                started=time.monotonic()
                replies=self.engine.chat(messages,params,use_tqdm=False,chat_template_kwargs={"enable_thinking":False})
                elapsed=(time.monotonic()-started)/len(batch)
                for (i,_,schema,signature),reply in zip(batch,replies,strict=True):
                    result=reply.outputs[0]
                    if result.finish_reason!="stop":
                        raise RuntimeError(f"Model output truncated for {prefix}/{i}")
                    answer=json.loads(result.text)
                    validate(schema,answer)
                    receipt=dict(signature=signature,answer=answer,usage=dict(input_tokens=len(reply.prompt_token_ids),
                                 output_tokens=len(result.token_ids),calls=1,seconds=elapsed))
                    save(path(i),receipt); data[i]=receipt
        return [data[i] for i in range(len(jobs))]




def history_card(v):
    return dict(killed=len(v["killed"]),reached=len(v["reached"]),unknown=len(v["unknown"]),
                example_kills=v["killed"][:4],example_reaches=v["reached"][:4])


def rank_model(engine,c,plan,cards,vectors,mode,memory, *, compiler_paths=None):
    since=time.monotonic()
    uid=c["post"]
    result_path=ROOT/engine.model/engine.project/"ranking"/f"{uid}-{mode}.json"
    if result_path.exists():
        result=read(result_path)
        if result["memory"]!=memory:
            raise ValueError("Saved ranking memory changed")
        return result
    by_id={row["id"]:row for row in plan["candidates"]}
    ids=sorted(by_id,key=lambda k:key("proposal50/order/"+k))
    aliases={key("proposal50/candidate/"+k)[:12]:k for k in ids}
    if len(aliases)!=len(ids):
        raise ValueError("Blinded candidate collision")
    groups={k:family(vectors[k],k) for k in ids}
    sizes={}
    for value in groups.values():
        sizes[value]=sizes.get(value,0)+1
    ranking=[]
    for alias,ident in aliases.items():
        card=cards[ident].copy()
        if mode!="code":
            card["parent_history"]=history_card(vectors[ident])
        if mode in ("grouped","rolling"):
            card["similar_parent_observations"]=sizes[groups[ident]]
        ranking.append((alias,card))
    batches=[]
    batch={}
    chars=0
    for alias,card in ranking:
        size=len(encode(card))
        if batch and (len(batch)>=12 or chars+size>35000):
            packet={"candidates":batch}
            if memory: packet["past_execution_feedback"]=memory
            batches.append((packet,decision_schema(batch)))
            batch={}; chars=0
        # Keep the original packet membership when measuring additional graph context.
        if compiler_paths is not None:
            card = {**card, "compiler_paths": compiler_paths[aliases[alias]]}
        batch[alias]=card; chars+=size
    if batch:
        packet={"candidates":batch}
        if memory: packet["past_execution_feedback"]=memory
        batches.append((packet,decision_schema(batch)))
    responses=engine.requests(f"{uid}/rank/{mode}",SELECT,batches)
    grades={aliases[a]:g for receipt in responses for a,g in receipt["answer"].items()}
    if set(grades)!=set(ids):
        raise ValueError("Rank coverage differs")
    order=sorted(ids,key=lambda k:(-grades[k],by_id[k]["distance"],k))
    if mode in ("grouped","rolling"):
        order=diversify(order,groups)
    result=dict(order=order,usage=add_usage(r["usage"] for r in responses),
                wall_seconds=time.monotonic()-since,memory=memory)
    save(result_path,result)
    return result






def filter_model(engine,c,cards,tests,vectors,selected,mode,memory):
    started=time.monotonic()
    result_path=ROOT/engine.model/engine.project/"filtering"/f"{c['post']}-{mode}.json"
    if result_path.exists():
        locked=read(result_path)
        if locked["selected"]!=selected or locked["memory"]!=memory:
            raise ValueError("Saved filter inputs changed")
        return locked["chosen"],locked["cost"]
    jobs,mapping=filter_packets(cards,tests,vectors,selected,mode,memory)
    responses=engine.requests(f"{c['post']}/filter/{mode}",FILTER,jobs)
    chosen=group_order(tests,selected,responses,mapping)
    cost=dict(usage=add_usage(r["usage"] for r in responses),wall_seconds=time.monotonic()-started)
    save(result_path,dict(selected=selected,memory=memory,chosen=chosen,cost=cost))
    return chosen,cost


def run_case(engine,c,memory):
    uid=c["post"]
    plan,raw,pre,post,truth=references(c)
    with lock(ROOT/engine.model/engine.project/f"{uid}.lock"):
        target=ROOT/engine.model/engine.project/"completed"/f"{uid}.json"
        if target.exists():
            record=read(target)
            if record["previous"]!=memory:
                raise ValueError(f"Sequential history changed for {uid}")
            return record
        tick=time.monotonic()
        cards=candidate_cards(c,plan)
        vectors=history_vectors(raw)
        setup=time.monotonic()-tick
        ranks={}
        for mode in ("code","raw","grouped"):
            ranks[mode]=rank_model(engine,c,plan,cards,vectors,mode,[])
        ranks["rolling"]=rank_model(engine,c,plan,cards,vectors,"rolling",memory) if memory else ranks["grouped"]
        order=[x["id"] for x in sorted(plan["candidates"],key=lambda x:(x["distance"],x["id"]))]
        ranks["parent_kill_count"]=dict(order=sorted(order,key=lambda i:-len(vectors[i]["killed"])))
        ranks["distance"]=dict(order=order)
        chosen=ranks["rolling"]["order"][:CAP]
        plain=ranks["code"]["order"][:CAP]
        original_tests=sorted(t for t,v in raw["original"].items() if v is not None)
        repo=repo_for(c)
        groups=test_context(plan,repo,original_tests)
        cap=math.ceil(len(original_tests)/4)
        heuristic={k:sorted(original_tests,key=lambda t:(t not in vectors[k]["killed"],
                                                         t not in vectors[k]["reached"],key("filter/"+t)))[:cap] for k in chosen}
        filt, f_cost=filter_model(engine,c,cards,groups,vectors,chosen,"rolling",memory)
        blind,b_cost=filter_model(engine,c,cards,groups,vectors,chosen,"fixed-code",[])
        e2e_plain,p_cost=filter_model(engine,c,cards,groups,vectors,plain,"pipeline-code",[])
        decisions={
            "run_all":{k:original_tests for k in chosen},
            "kill_reach":heuristic,
            "filter_no_history":blind,
            "full_pipeline":filt,
            "plain_pipeline":e2e_plain,
        }
        decision_file=ROOT/engine.model/engine.project/"native"/f"{uid}.json"
        save(decision_file.with_suffix(".decision.json"),dict(selected=chosen,test_plans=decisions,previous=memory))
        if decision_file.exists():
            cached=read(decision_file)
            if cached["decisions"] != decisions:
                raise ValueError("Saved native choices differ from frozen decisions")
            native=cached["runs"]
        else:
            native=execute(plan,repo,decisions)
            save(decision_file,dict(decisions=decisions,runs=native))
        evidence=observations(plan,raw,native["full_pipeline"])
        schema=dict(type="object",properties={"summary":{"type":"string"}},required=["summary"],
                    additionalProperties=False)
        start=time.monotonic()
        feedback=engine.requests(f"{uid}/feedback",FEEDBACK,[(dict(execution=evidence),schema)])[0]
        feedback_time=time.monotonic()-start
        summary=dict(post=uid,date=int(c["date"]),summary=feedback["answer"]["summary"][:1000],
                     observed_mutants=len(evidence),observed_pairs=sum(x["observed"] for x in evidence),
                     witness_pairs=sum(x["confirmed_witnesses"] for x in evidence))
        def evaluate(rank):
            pos=[i+1 for i,k in enumerate(rank) if truth[k]["relevant"] is True]
            return dict(positive_ranks=pos,unknown_top20=sum(truth[k]["relevant"] is None for k in rank[:CAP]))
        filter_costs=dict(full_pipeline=f_cost,filter_no_history=b_cost,plain_pipeline=p_cost)
        record=dict(post=uid,project=c["project"],case=c["case"],date=int(c["date"]),candidates=c["size"],previous=memory,
                    ranks={m:{**evaluate(result["order"]),**{k:v for k,v in result.items() if k in ("usage","wall_seconds")}}
                            for m,result in ranks.items()},
                    reruns={name:{**score_filters(pre,post,run),**{k:run[k] for k in ("wall_seconds","setup_seconds")}}
                            for name,run in native.items()},filter_costs=filter_costs,feedback_usage=feedback["usage"],
                    feedback_time=feedback_time,context_seconds=setup,memory=summary)
        save(target,record)
        print(engine.model,c["case"],"ranking, reruns and feedback complete",flush=True)
        return record


def run(model,project):
    if (JDK/"bin/java").is_file():
        os.environ.setdefault("JAVA_HOME",str(JDK))
    spec=read(ROOT/"protocol.json")
    cases=sorted((c for c in population() if c["project"]==project),key=lambda c:(int(c["date"]),c["post"]))
    with lock(ROOT/model/project/"project.lock"):
        engine=Engine(model,project)
        mem=[]
        for c in cases:
            allowed=[record for record in mem if record["date"]<int(c["date"])][-KEEP:]
            record=run_case(engine,c,allowed)
            mem.append(record["memory"])
        save(ROOT/model/project/"completion.json",dict(model=model,project=project,completed=len(cases),
             protocol=hashlib.sha256(encode(spec).encode()).hexdigest()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run"))
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--project",choices=(*PROJECTS,CLI))
    args=parser.parse_args()
    if args.stage=="prepare":
        prepare()
    else:
        if not args.model or not args.project:
            parser.error("run requires --model and --project")
        run(args.model,args.project)


if __name__=="__main__":
    main()
