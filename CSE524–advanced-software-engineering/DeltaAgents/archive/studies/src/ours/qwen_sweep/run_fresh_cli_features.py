"""Collect test evidence and blinded model features on unused Defects4J Commons CLI cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import os
import time
from pathlib import Path

from codex_blind import SYSTEM, key, normalize
from cohort_data import BATCH, CACHE, HistoricalSource, read, save
from extract import LocalQwen, run_batch
from ours.llm_augmentation.semantics import COMMIT_FEATURES, MUTANT_FEATURES, SCHEMAS, validate_response
from run_cli_expansion import CSV, REPO, configure, measure
from run_sol_sweep import COMMIT_PROMPT, RUN, classify, dispatch

ROOT = CACHE/"history-static-ablation"/"fresh-cli"
SOL_WORK = "history-static-fresh-cli-v1"


def prepare():
    with CSV.open(newline="") as stream:
        # Every active case before the already reported CLI-25–40 block.
        identifiers = sorted(int(row["bug.id"]) for row in csv.DictReader(stream) if int(row["bug.id"]) < 25)
    cases = configure(identifiers, output=ROOT)
    for c in cases:
        uid = c["post"]
        path = Path(c["path"])
        source = HistoricalSource(REPO,[c["java_source"]])
        _, evidence = source.commit(uid)
        diff, clipped = source.git("diff","--no-ext-diff","--no-textconv","--no-renames",
                                   c["pre"],uid,"--",c["java_source"],limit=24000)
        save(path/"evidence.json",dict(evidence,production_diff=diff,diff_truncated=clipped))


def cases():
    return read(ROOT/"cohort.json")["cases"]


def qwen():
    work = ROOT/"qwen8"
    pending = [c for c in cases() if not (work/"features"/(c["post"]+".json")).is_file()]
    if not pending:
        return
    tick = time.monotonic()
    llm = LocalQwen()
    for c in pending:
        uid = c["post"]
        path = Path(c["path"])
        intent_file = work/"intents"/(uid+".json")
        if not intent_file.exists():
            output, cost = llm.batch("commit_intent",[read(path/"evidence.json")])
            save(intent_file,dict(result=output[0],cost=cost))
        intent = read(intent_file)
        source = HistoricalSource(REPO,[c["java_source"]])
        rows, usage = {}, [intent["cost"]]
        for offset in range(0,c["size"],BATCH):
            target = work/"batches"/f"{uid}-{offset:04}.json"
            if not target.exists():
                save(target,run_batch(llm,work,c,offset,6,False,source=source))
            receipt = read(target)
            rows.update(zip(receipt["ids"],receipt["settings"]["0"]["decisions"],strict=True))
            usage.append(receipt["cost"])
        if len(rows)!=c["size"]:
            raise ValueError(f"Missing Qwen3-8B features for {uid}")
        save(work/"features"/(uid+".json"),dict(commit=intent["result"],mutants=rows,usage=usage))
        print("Qwen3-8B",c["case"],len(rows),flush=True)
    save(work/"timing.json",dict(seconds=time.monotonic()-tick,completed=len(pending)))


def sol():
    work = ROOT/"sol"
    pending = [c for c in cases() if not (work/"features"/(c["post"]+".json")).is_file()]
    if not pending:
        return
    tick = time.monotonic()

    def get_intent(c):
        uid = c["post"]
        classify(f"{SOL_WORK}/commit/{uid}",COMMIT_PROMPT,read(Path(c["path"])/"evidence.json"),
                 SCHEMAS["commit_intent"],lambda reply:validate_response("commit_intent",reply),timeout=240)

    dispatch(pending,get_intent,6,None)
    jobs = []
    tracking = {}
    for c in pending:
        uid = c["post"]
        intent = read(RUN/"answers"/SOL_WORK/"commit"/(uid+".json"))
        rows = sorted(read(Path(c["path"])/"plan.json")["candidates"],key=lambda r:key("full-order/"+r["id"]))
        source = HistoricalSource(REPO,[c["java_source"]])
        aliases = {key("full-alias/"+r["id"])[:10]:r["id"] for r in rows}
        if len(aliases)!=len(rows):
            raise ValueError("Sol aliases collided")
        tracking[uid] = (intent,aliases,[])
        for offset in range(0,len(rows),24):
            cards = {}
            for row in rows[offset:offset+24]:
                alias = key("full-alias/"+row["id"])[:10]
                context = source.window(uid,row["file"],row["line"],24)
                cards[alias] = dict(file=row["file"],function=row["function"],anchor=row["line"],
                                    column=row["column"],old=row["original"],new=row["replacement"],lines=context["lines"])
            name = f"{SOL_WORK}/r24/{uid}-{offset:04}"
            packet = dict(intent=intent["answer"],candidates=cards)
            save(work/"packets"/f"{uid}-{offset:04}.json",packet)
            jobs.append((name,packet))
            tracking[uid][2].append((name,packet))

    def verify(job):
        name,packet = job
        props = {alias:{"type":"string","pattern":"^[0-3][0-4][0-3][0-5][0-2]/(-|[0-9]+(, *[0-9]+)?)$"}
                 for alias in packet["candidates"]}
        schema = dict(type="object",properties=props,required=list(props),additionalProperties=False)
        classify(name,SYSTEM,packet,schema,lambda reply:normalize(reply,packet),timeout=240)

    dispatch(jobs,verify,6,None)
    for uid,(intent,aliases,records) in tracking.items():
        mutants, usage = {}, [intent["usage"]]
        for name,packet in records:
            receipt = read(RUN/"answers"/(name+".json"))
            for alias, values in normalize(receipt["answer"],packet).items():
                mutants[aliases[alias]] = {k:choices[i] for i,(k,choices) in zip(values,MUTANT_FEATURES.items(),strict=True)}
            usage.append(receipt["usage"])
        if set(mutants)!=set(aliases.values()) or not all(k in intent["answer"] for k in COMMIT_FEATURES):
            raise ValueError("Incomplete Sol features")
        save(work/"features"/(uid+".json"),dict(commit=intent["answer"],mutants=mutants,usage=usage))
        print("GPT-6.2 Sol (Low)",uid,len(mutants),flush=True)
    save(work/"timing.json",dict(seconds=time.monotonic()-tick,completed=len(pending)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","oracle","qwen","sol"))
    args = parser.parse_args()
    if args.stage == "oracle":
        os.environ["GDM_JAVA_LEGACY_JARS"] = str(ROOT/"legacy-jars")
        measure(cases(),24,output=ROOT)
    else:
        {"prepare":prepare,"qwen":qwen,"sol":sol}[args.stage]()


if __name__ == "__main__":
    main()
