"""Freeze, score and replay the full 50-commit Sol RIP follow-up."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import tarfile
from statistics import mean

import history_prompt_study as study

REPORT = study.ROOT / "docs/final-evaluation/sol-rip-50"
WORK = study.WORK.parent / "sol-rip-50-v1"
ARMS = ("code", "rip_code", "rip_parent")
BASELINES = ("distance", "parent_kills", "ensemble")


def checksum(obj):
    return hashlib.sha256(study.pack(obj).encode()).hexdigest()


def compressed(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def freeze():
    from history_prompt_inputs import case_inputs, load_cases
    from history_prompt_retrieval import case_memory

    manifest = load_cases()
    old = study.inputs()
    inputs = {}
    for meta in manifest:
        uid = meta["post"]
        if uid in old:
            c = old[uid]
        else:
            order, cards, parent, prose = case_inputs(meta)
            c = dict(order=order, cards=cards, parent=parent, prose=prose,
                     retrieved=case_memory(meta, manifest))
        groups = list(study.chunks(c, "full"))
        inputs[uid] = dict(project=meta["project"], case=meta["case"], date=meta["date"],
                           reused=old.get(uid, {}).get("split")=="final", groups=groups,
                           **{k:c[k] for k in ("cards", "order", "parent")})
    if len(inputs)!=50 or sum(v["reused"] for v in inputs.values())!=12 or sum(len(v["order"]) for v in inputs.values())!=4007:
        raise ValueError("Frozen cohort dimensions changed")
    study.store(REPORT/"inputs.json.gz", inputs)
    return inputs


def packets(cases):
    rows, ids = {}, {}
    for uid, c in cases.items():
        for idx, group in enumerate(c["groups"]):
            schema = dict(type="object",properties={"grades":{"type":"string", "pattern":f"^[0-4]{{{len(group)}}}$"}},
                          additionalProperties=False, required=["grades"])
            for condition in ARMS:
                key=f"{uid}/full/{idx:04}/{condition}"
                rows[key] = dict(key=key,pair_group=f"{uid}/full/{idx:04}",
                                 system=study.instruction(condition),prompt=study.pack(study.packet(c,group,condition)),
                                 schema=schema)
                ids[key] = group
    return rows,ids


def validate(row, job, ids, runtime):
    grades = row["answer"]["grades"]
    if (row["signature"] != checksum([runtime,job["system"],job["prompt"],job["schema"]])
            or len(grades)!=len(ids) or set(grades)-set("01234")):
        raise ValueError(f"Unmatched prompt or grades: {job['key']}")
    if row.get("candidate_ids",ids)!=ids:
        raise ValueError(f"Unmatched site identities: {job['key']}")


def previously(cases, jobs, ids):
    old = compressed(study.REPORT/"graded-receipts.json.gz")["stages"]["final-sol"]
    reused = {}
    for r in old["receipts"]:
        key=r["key"]
        if key in jobs and cases[key.split("/")[0]]["reused"]:
            runtime = old["runtimes"][r["runtime_id"]]
            validate(r,jobs[key],ids[key],runtime)
            reused[key] = {**r,"runtime":runtime}
    expected = {k for k in jobs if cases[k.split("/")[0]]["reused"]}
    if set(reused)!=expected or len(expected)!=372:
        raise ValueError("Reused judgments do not cover original 12")
    return reused


def prepare():
    inputs=compressed(REPORT/"inputs.json.gz") if (REPORT/"inputs.json.gz").exists() else freeze()
    rows, ids = packets(inputs)
    old = previously(inputs,rows,ids)
    new = [r for k,r in rows.items() if k not in old]
    policy=(REPORT/"protocol.md").read_bytes()
    registration=dict(protocol_sha256=hashlib.sha256(policy).hexdigest(),
                      prompts_sha256=checksum(rows),packets=len(rows),new=len(new),reused=len(old),
                      new_membership_sha256=checksum({r["key"]:ids[r["key"]] for r in new}))
    study.store(REPORT/"registration.json",registration)
    path=WORK/"fresh-jobs.jsonl"
    payload="".join(study.pack(r)+"\n" for r in new).encode()
    if path.exists() and path.read_bytes()!=payload:
        raise ValueError("Jobs changed during resumption")
    study.atomic_bytes(path,payload)
    print(registration,flush=True)


def extract_fresh():
    rows=[]
    runtimes={}
    source=WORK/"fresh-receipts.jsonl"
    keep=("key","answer","signature","prompt_sha256","seconds","calls","input_tokens","output_tokens",
          "cached_input_tokens","batch_started_unix","batch_finished_unix","usage")
    threads=set()
    for line in source.read_text().splitlines():
        raw=json.loads(line)
        if raw["thread_id"] in threads:
            raise ValueError("Blind session reused for fresh packets")
        threads.add(raw["thread_id"])
        runtime_id=checksum(raw["runtime"])
        runtimes[runtime_id]=raw["runtime"]
        row={k:raw[k] for k in keep}
        row["runtime_id"]=runtime_id
        row["attempts"]=[{k:v for k,v in a.items() if k in ("seconds","status","usage")} for a in raw["attempts"]]
        rows.append(row)
    if len(rows)!=study.read(REPORT/"registration.json")["new"]:
        raise ValueError(f"Only {len(rows)} new responses")
    failures=[]
    logdir=WORK.parent/"history-prompt-sol"/hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:24]
    for path in sorted(logdir.glob("*.json")):
        log=study.read(path)
        failures.append({key:log.get(key) for key in ("key","attempt","seconds","usage")})
    return dict(runtimes=runtimes, rows=sorted(rows,key=lambda row:row["key"]),failed_attempts=failures)


def evaluate(archive):
    import history_prompt_report as metrics

    cases=compressed(REPORT/"inputs.json.gz")
    dataset=study.ROOT/"datasets/cohort-50"
    manifest=study.read(dataset/"manifest.json")
    with tarfile.open(dataset/manifest["archive"]["path"]) as reference:
        for meta in manifest["cases"]:
            c=cases[meta["post"]]
            with reference.extractfile(meta["path"]+"/plan.json") as source:
                candidates=json.load(source)["candidates"]
            reference_order=[v["id"] for v in sorted(candidates,key=lambda v:(v["distance"],v["id"]))]
            blinded=sorted(reference_order,key=lambda ident: hashlib.sha256(("hp-v1/"+ident).encode()).digest())
            if reference_order!=c["order"] or blinded!=[i for group in c["groups"] for i in group]:
                raise ValueError("Source candidate identity, grade tie order or blinded presentation changed")
    jobs,ids=packets(cases)
    old=previously(cases,jobs,ids)
    reg=study.read(REPORT/"registration.json")
    if (checksum(jobs)!=reg["prompts_sha256"] or len(jobs)!=reg["packets"]
            or checksum({k:v for k,v in ids.items() if k not in old})!=reg["new_membership_sha256"]
            or hashlib.sha256((REPORT/"protocol.md").read_bytes()).hexdigest()!=reg["protocol_sha256"]):
        raise ValueError("Frozen registration no longer agrees with inputs, protocol, or membership")
    rows=dict(old)
    old_runtimes={checksum(r["runtime"]) for r in old.values()}
    if set(archive["runtimes"])!=old_runtimes or any(checksum(r)!=i for i,r in archive["runtimes"].items()):
        raise ValueError("Inference model, version or isolation flags differ from original")
    for r in archive["rows"]:
        k=r["key"]
        if k in rows: raise ValueError(f"Duplicated receipt {k}")
        validate(r,jobs[k],ids[k],archive["runtimes"][r["runtime_id"]])
        text=jobs[k]["system"]+"\n"+jobs[k]["prompt"]
        if hashlib.sha256(text.encode()).hexdigest()!=r["prompt_sha256"]:
            raise ValueError(f"Transmitted input differs for {k}")
        rows[k]=r
    if rows.keys()!=jobs.keys(): raise ValueError("New and reused receipts do not cover all planned jobs")
    if any(v["calls"]!=len(v.get("attempts",[0])) for v in rows.values()):
        raise ValueError("Receipt attempt counts differ")
    truth=study.truth_ids()
    ensemble=metrics.ensemble_baseline(cases,truth)
    grades=defaultdict(lambda:defaultdict(dict))
    for key,r in rows.items():
        uid,_,_,arm=key.split("/")
        v=grades[arm][uid]
        if v.keys() & set(ids[key]): raise ValueError("Duplicate grade within arm")
        v.update(zip(ids[key], map(int,r["answer"]["grades"]),strict=True))
    methods=BASELINES+ARMS
    per_commit={}
    for uid,c in cases.items():
        order=c["order"]
        if len(set(order))!=len(order) or set(order)!=set(c["cards"]):
            raise ValueError("Invalid candidate universe")
        if any(grades[a][uid].keys()!=set(order) for a in ARMS):
            raise ValueError("Unequal candidate pools")
        rankings={"distance":order,"parent_kills":study.parent_order(c)}
        rankings.update({a:sorted(order,key=lambda i:-grades[a][uid][i]) for a in ARMS})
        metrics_by_arm={}
        for a in methods:
            pos=ensemble[uid] if a=="ensemble" else [rank for rank,i in enumerate(rankings[a],1) if i in truth[uid]]
            metrics_by_arm[a]=metrics.case_scores(pos,len(order))
        per_commit[uid]={k:c[k] for k in ("project","case","reused")}
        delta={}
        for a,b in (("rip_code","code"),("rip_parent","code"),("rip_parent","rip_code")):
            before,after=metrics_by_arm[b],metrics_by_arm[a]
            delta[a+"_vs_"+b]=dict(
                macro_aur20=None if not truth[uid] else after["aur"]-before["aur"],
                hits20=after["hits"]["20"]-before["hits"]["20"])
        per_commit[uid].update(size=len(order),positives=len(truth[uid]),arms=metrics_by_arm,deltas=delta)
    # Verify coverage, labels, pooling and the three old rankings a second way.
    old_results=study.read(study.REPORT/"results.json")["stages"]["final-sol"]["arms"]
    for uid,c in per_commit.items():
        if c["reused"] and any(c["arms"][a]!=old_results["full/"+a]["per_commit"][uid] for a in ARMS):
            raise ValueError("Old packet scores disagree with the separate publication")
    core12=[uid for uid,c in cases.items() if c["project"]=="coreutils-18" and c["case"]=="12"]
    if len(core12)!=1: raise ValueError("Expected Coreutils 12")
    subsets={"all": list(cases), "additional_38":[u for u,c in cases.items() if not c["reused"]],
             "original_12":[u for u,c in cases.items() if c["reused"]],
             "without_coreutils_12":[u for u in cases if u!=core12[0]]}
    for project in sorted({c["project"] for c in cases.values()}):
        subsets[project]=[u for u,c in cases.items() if c["project"]==project]
    summaries={}
    for label, us in subsets.items():
        methods_summary={}
        costs={}
        for a in methods:
            su={uid:per_commit[uid]["arms"][a] for uid in us}
            ref={uid:per_commit[uid]["arms"]["code"] for uid in us}
            ag=metrics.aggregate(list(su.values()))
            # Direct definition of mean@1..20 independent of the loss-by-rank formula.
            check=mean(mean(sum(n<=k for n in x["positive_ranks"])/x["positives"] for k in range(1,21))
                       for x in su.values() if x["positives"])
            if abs(ag["macro_aur20"]-check)>1e-12:
                raise ValueError("Macro early recall mismatch")
            ag["vs_code"]=metrics.paired(ref,su)
            methods_summary[a]=ag
            if a in ARMS:
                selected=[r for k,r in rows.items() if k.split("/")[0] in us and k.split("/")[-1]==a]
                costs[a]=metrics.costs(selected)
        summaries[label]=dict(metrics=methods_summary,cost=costs)
    failures=archive["failed_attempts"]
    us=[u for x in failures for u in (x.get("usage") or [])]
    overhead=dict(attempts=len(failures), unknown_usage=sum(not x.get("usage") for x in failures),
                  input_tokens=sum(x["input_tokens"] for x in us),output_tokens=sum(x["output_tokens"] for x in us),
                  seconds=sum(x["seconds"] for x in failures))
    if len(archive["rows"])!=702 or len(old)!=372: raise ValueError("Unexpected reuse/expansion counts")
    start=min(r["batch_started_unix"] for r in archive["rows"])
    end=max(r["batch_finished_unix"] for r in archive["rows"])
    return dict(registration=reg,subsets=summaries,per_commit=per_commit,fresh_failed_attempts=overhead,
                fresh_start_unix=start,fresh_end_unix=end,fresh_elapsed_seconds=end-start)


def markdown(result):
    labels={"distance":"Changed-line distance","parent_kills":"Parent kill count",
            "ensemble":"MuDelta-inspired static ensemble","code":"Code only","rip_code":"Code + RIP",
            "rip_parent":"Code + RIP + parent observations"}
    sets=result["subsets"]
    whole=sets["all"]["metrics"]
    addition=sets["additional_38"]["metrics"]
    lines=["# GPT-6.2 Sol (Low) and RIP-guided mutant ranking on 50 commits","",
           f"RIP with parent observations located {whole['rip_parent']['hits']['20']}/76 confirmed relevant mutants "
           f"by rank 20, compared with {whole['code']['hits']['20']}/76 using the same code alone. "
           f"On the additional 38 commits the mean recall over ranks 1–20 went from "
           f"{addition['code']['macro_aur20']:.1%} with code alone to {addition['rip_parent']['macro_aur20']:.1%} "
           "with RIP and parent observations. The early-recall gain that motivated the expansion did not repeat on those commits.","",
           "50 commits, 4,007 candidates, 76 confirmed relevant mutants, 18 positive-bearing commits. "
           "All three prompt conditions grade every candidate with anonymized code and no tools. "
           "The 12 commits that motivated this expansion contribute 372 reused packet responses. "
           "We ran 702 new authenticated sessions on the other 38. The latest 12 were selected chronologically within each project. "
           "Earlier project analyses had already used the underlying benchmark throughout.","",
           "| Method | Mean Recall@1–20 | Hits @5 | Hits @10 | Hits @20 | Input tokens | Output tokens |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    full=sets["all"]
    for a,name in labels.items():
        m=full["metrics"][a]; cost=full["cost"].get(a,{})
        lines.append(f"| {name} | {m['macro_aur20']:.1%} | {m['hits']['5']}/76 | {m['hits']['10']}/76 | {m['hits']['20']}/76 | "
                     f"{cost.get('input_tokens',0):,} | {cost.get('output_tokens',0):,} |")
    lines+=["","Mean Recall@1–20 gives each commit with at least one confirmed positive the same weight and averages every integer prefix. "
            "The pooled hit counts can be divided by 76 for pooled recall. Baselines share the same candidate universe; "
            "the static ensemble was trained on prior labeled commits and the parent rule needs archived executions.","",
            "## Where did the effect appear?","",
            "| Scope | Positives | Code | RIP | RIP + parent | RIP + parent vs code (win/tie/loss) |",
            "|---|---:|---:|---:|---:|---:|"]
    for scope in ("all","additional_38","original_12","without_coreutils_12","coreutils-18","commons-csv-16","commons-cli-expansion"):
        m=sets[scope]["metrics"]; paired=m["rip_parent"]["vs_code"]
        lines.append(f"| {scope.replace('_',' ')} | {m['code']['positives']} | {m['code']['macro_aur20']:.1%} | "
                     f"{m['rip_code']['macro_aur20']:.1%} | {m['rip_parent']['macro_aur20']:.1%} | "
                     f"{paired['win']}/{paired['tie']}/{paired['loss']} |")
    remaining=[c for c in result["per_commit"].values() if c["positives"]]
    lines+=["", "The three largest absolute per-commit changes in the primary contrast are shown below. "
            "Each positive-bearing commit contributes equally to the primary mean.", "",
            "| Project and case | Confirmed | Code only | RIP + parent | Difference | Change in hits @20 |",
            "|---|---:|---:|---:|---:|---:|"]
    for c in sorted(remaining, key=lambda c:(-abs(c["deltas"]["rip_parent_vs_code"]["macro_aur20"]),c["project"],c["case"]))[:3]:
        a=c["arms"]; d=c["deltas"]["rip_parent_vs_code"]
        lines.append(f"| {c['project']} {c['case']} | {c['positives']} | {a['code']['aur']:.1%} | "
                     f"{a['rip_parent']['aur']:.1%} | {100*d['macro_aur20']:+.1f} pp | {d['hits20']:+d} |")
    lines+=["","## Cost of the additional 38 commits","",
            f"The new calls spanned {result['fresh_elapsed_seconds']:.1f} seconds from the first scored request's "
            "start to the last scored response. The initial run used 20 workers and resumed with 14 after "
            "the Codex CLI retried its WebSocket connection over HTTPS. The successful retry kept all prompt and model settings. "
            "The table below sums individual session times, including overlapping requests. Input tokens include cached input.",
            "","| Condition | Requests | Input | Cached input | Output | Summed session seconds |",
            "|---|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        c=sets["additional_38"]["cost"][a]
        lines.append(f"| {labels[a]} | {c['requests']} | {c['input_tokens']:,} | {c['cached_input_tokens']:,} | "
                     f"{c['output_tokens']:,} | {c['seconds']:.1f} |")
    e=result["fresh_failed_attempts"]
    lines+=[f"","New failed attempts: "+str(e["attempts"])+f" (additional reported {e['input_tokens']:,} input and "
            f"{e['output_tokens']:,} output tokens; {e['unknown_usage']} attempts with no reported usage).",
            "","[Protocol](protocol.md) · [Per-commit metrics, all scopes, and costs](results.json) · [Registration](registration.json)",
            "","[Frozen candidate inputs](inputs.json.gz) · [New scored responses](fresh-receipts.json.gz) · "
            "[Original twelve-commit comparison and reused responses](../history-prompts/README.md)",
            "","From the repository root, recompute the metrics and compare the twelve reused commits' "
            "per-commit rankings with the original publication. No model or GPU is required.","",
            "```sh","python3 -B src/ours/qwen_sweep/sol_rip_50.py verify","```","",
            "To run the 702 fresh requests using the frozen input snapshot, run the following commands from the repository "
            "root in the project’s model environment with an authenticated ChatGPT Codex CLI. "
            "Existing matching receipts are verified and skipped. A new service run can return different grades.",
            "","```sh","python3 -B src/ours/qwen_sweep/sol_rip_50.py prepare",
            "stage=.local/datasets/mutation-selection/sol-rip-50-v1",
            "python3 -B src/ours/qwen_sweep/history_prompt_sol.py --input \"$stage/fresh-jobs.jsonl\" \\",
            "    --output \"$stage/fresh-receipts.jsonl\" --workers 14 --floor 0","```",""]
    return "\n".join(lines)


def report(verify):
    dest=REPORT/"fresh-receipts.json.gz"
    archive=compressed(dest) if verify else extract_fresh()
    result=evaluate(archive)
    if verify:
        if result!=study.read(REPORT/"results.json"):
            raise ValueError("Frozen results differ")
        print("Verified 50 commits, 4,007 candidates and all 1,074 packet signatures, memberships, grades, rankings and costs.")
    else:
        study.store(dest,archive)
        study.store(REPORT/"results.json",result)
        (REPORT/"README.md").write_text(markdown(result))
        print("Wrote report and portable verification evidence",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","report","verify"))
    action=parser.parse_args().action
    if action=="prepare":
        prepare()
    else:
        report(action=="verify")
