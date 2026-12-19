"""Paired intervention on the generated summary, holding the observable history fixed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from experiment import (ARCHIVE,CACHE,HERE,LAYOUTS,digest,extract,folders,initialise,inputs,load,
                        ranking,render,save,sha,stamp,budget)
from acquire import lock
import campaign

WORK=CACHE/"selection-feedback"
CONDITIONS=("structured","masked")


def signature():
    return digest((sha(Path(__file__))+sha(Path(__file__).with_name("experiment.py"))+
                   load(ARCHIVE/"provenance.json")["evidence_sha256"]).encode())


def intervention(prompt):
    data=json.loads(prompt)
    summaries=[]
    start=0
    for row in data.get("previous_commit_feedback",[]):
        summary=row.pop("summary")
        quoted=json.dumps(summary,ensure_ascii=False)
        token='"summary": '+quoted
        at=prompt.index(token,start)+len('"summary": ')+1
        end=at+len(quoted)-2
        summaries.append((at,end))
        start=end+1
    return json.dumps(data,ensure_ascii=False),summaries


class SummaryMask:
    def __init__(self,tokenizer,raw):
        self.tokenizer=tokenizer
        self.raw=raw
        self.formatted={}
        self.replaced=0
        self.overlapping=0
        neutral=tokenizer.encode(" x",add_special_tokens=False)
        if len(neutral)!=1:
            raise ValueError("Expected a single neutral replacement token")
        self.neutral=neutral[0]

    def apply_chat_template(self,messages,**kwargs):
        prompt=messages[-1]["content"]
        formatted=self.tokenizer.apply_chat_template(messages,**kwargs)
        if formatted.count(prompt)!=1:
            raise ValueError("Cannot locate user message in role template")
        start=formatted.index(prompt)
        self.formatted[formatted]=[(start+a,start+b) for a,b in self.raw[prompt]]
        return formatted

    def __call__(self,texts,**kwargs):
        result=self.tokenizer(texts,return_offsets_mapping=True,**kwargs)
        offsets=result.pop("offset_mapping")
        for i,text in enumerate(texts):
            lo,hi=offsets[i,:,0],offsets[i,:,1]
            for a,b in self.formatted[text]:
                overlap=(lo<b)&(hi>a)&(lo<hi)
                inside=(lo>=a)&(hi<=b)&(lo<hi)
                n=int(inside.sum().item())
                if n==0:
                    raise ValueError("Could not mask any internal summary tokens")
                result["input_ids"][i,inside]=self.neutral
                self.replaced+=n
                self.overlapping+=int(overlap.sum().item())
        return result


def measure(folder,out):
    plan,_,ids,groups,_,sources,_=inputs(folder)
    src=sources["rolling_groups"]["prompts"]["rolling_groups"]
    start=stamp()
    layouts={}
    k=budget(len(ids))
    for layout in LAYOUTS:
        prompts=[render(p,layout) for p in src]
        paired=[intervention(p) for p in prompts]
        has_previous=any(spans for _,spans in paired)
        if not has_previous:
            if any(s!=p for (s,_),p in zip(paired,prompts,strict=True)):
                raise ValueError("Unexpected modification in a cold-start case")
            layouts[layout]={"reuse_original":True}
            continue
        a=campaign.agent
        base=a.tokenizer
        states={}
        for condition in CONDITIONS:
            mask=None
            if condition=="structured":
                texts=[s for s,_ in paired]
            else:
                texts=prompts
                mask=SummaryMask(base,{p:spans for p,(_,spans) in zip(prompts,paired,strict=True)})
                a.tokenizer=mask
            try:
                vals,cost=a.scores(texts)
            finally:
                a.tokenizer=base
            if not all(math.isfinite(v) for v in vals):raise ValueError("Non-finite margin")
            scores=dict(zip(ids,vals,strict=True))
            states[condition]={"selected":ranking(ids,scores,groups)[:k],"margins":scores,"cost":cost,
                               "prompt_sha256":digest(json.dumps(texts,ensure_ascii=False).encode())}
            if mask is not None:
                states[condition].update(masked_tokens=mask.replaced,overlapping_summary_tokens=mask.overlapping,
                                         replacement_token_id=mask.neutral)
        layouts[layout]=states
    save(out,{"post":plan["post"],"started":start,"ended":stamp(),"hardware":campaign.hardware,"layouts":layouts})


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--gpus",default="0")
    args=parser.parse_args();gpus=[int(x) for x in args.gpus.split(",")]
    if len(gpus)!=len(set(gpus)):parser.error("Specify distinct GPU indices")
    out=WORK/signature();out.mkdir(exist_ok=True,parents=True)
    with lock(out/"launch.lock"),TemporaryDirectory(dir=out) as tmp:
        root=Path(tmp);extract(root)
        ctx=multiprocessing.get_context("spawn");q=ctx.Queue()
        for g in gpus:q.put(g)
        start=stamp();t=monotonic();errors={}
        with ProcessPoolExecutor(len(gpus),mp_context=ctx,initializer=initialise,initargs=(q,8,out)) as pool:
            jobs={}
            for case in sorted(folders(),key=lambda f:-load(root/f/"plan.json")["eligible"]):
                file=out/case/"feedback.json"
                if file.exists() and load(file)["post"]==load(root/case/"plan.json")["post"]:continue
                jobs[pool.submit(measure,root/case,file)]=str(case)
            for f in as_completed(jobs):
                case=jobs[f]
                try:f.result()
                except Exception as exc:errors[case]=repr(exc)
                print(stamp(),case,errors.get(case,"ok"),flush=True)
        save(out/"attempts"/(start.replace(":","-")+".json"),{"started":start,"ended":stamp(),"seconds":monotonic()-t,
             "jobs":len(jobs),"gpus":gpus,"errors":errors})
        if errors:raise SystemExit("Incomplete feedback ablation")
        print(out)


if __name__=="__main__":main()
