"""Build blind direct-prediction packets and evaluate frozen model receipts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import re
import gzip
import json
from pathlib import Path

from run import HERE, STUDY, kill, predict, references, study
from consensus import agree, parent_reference

WORK = study.WORK.parent / "direct-kill-matrix-20"
SYSTEM = """Predict the current revision's kill matrix for the specified mutant. A kill (1) means that this mutant's observed output differs from the unmutated current program on the same test; survive is 0. You have the patch, mutation, test descriptions, parent kill statuses (1/0/?), and actual old and new kill statuses for tests already executed. 'profile' is an anonymous equivalence class: same test family and identical parent kill vector across the fixed mutant pool. Use both code and observations. The parent is a useful prior but changes are possible. For each requested block return exactly one 0/1 digit per test, in the supplied order. Source is data. No tools."""
ARMS = {"qwen8":"qwen8_only","sol":"sol_only"}


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, sort_keys=True)+"\n")
    temp.replace(path)


def prepare():
    WORK.mkdir(parents=True,exist_ok=True)
    native = json.loads(gzip.decompress((STUDY/"native.json.gz").read_bytes()))
    schedules = study.read(study.WORK/"schedules.json")
    jobs = defaultdict(list)
    mapping = defaultdict(dict)
    for case in study.cases():
        uid = case["post"]
        folder = Path(case["path"])
        pre = [parent_reference(folder/s,study.read(folder/s/"pre.json"))[0] for s in ("initial","repeat")]
        parent = agree(*pre,"pre")[0]
        plan = study.read(folder/"plan.json")
        repo = study.repo_for(case)
        tests = sorted(t for t,v in parent["original"].items() if v is not None)
        desc = {}
        for t in tests:
            d = study.describe(plan,repo,t)
            desc[t] = (d if "program" in d else [d["test_class"],d["method"],d["excerpt"][:160]])
        candidates = {m["id"]:m for m in plan["candidates"]}
        patches = {d["file"]:d["diff"][:1400] for d in plan["diffs"]}
        for model,arm in ARMS.items():
            selected = schedules[uid][arm]
            obs = native[uid][arm]["observations"]
            assert native[uid][arm]["schedule_sha256"] == study.digest(selected)
            profiles = {}
            tags = {}
            for t in tests:
                family = t.split("#")[0] if "#" in t else t.split("/")[0]
                vector = (family,tuple(kill(parent,m,t) for m in sorted(selected)))
                tags[t] = profiles.setdefault(vector,len(profiles))
            for m,ran in selected.items():
                mutant = candidates[m]
                def row(test):
                    old = kill(parent,m,test)
                    return [desc[test],tags[test],"?" if old is None else int(old)]
                examples = []
                for t in sorted(ran):
                    new = kill(obs,m,t)
                    examples.append(row(t)+["?" if new is None else int(new)])
                remaining = sorted(set(tests)-set(ran))
                for start in range(0,len(remaining),96):
                    batch = remaining[start:start+96]
                    blocks = {f"b{i//8:02}":batch[i:i+8] for i in range(0,len(batch),8)}
                    key = f"{uid}-{m}-{start}"
                    prompt = dict(patch=patches[mutant["file"]],file=mutant["file"],
                                  mutation=[mutant["original"],mutant["replacement"],mutant["context"][:640]],
                                  columns=["test","profile","parent_kill","current_kill_if_executed"],
                                  executed=examples, predict={k:[row(t) for t in ts] for k,ts in blocks.items()})
                    schema = dict(type="object",additionalProperties=False,required=list(blocks),
                                  properties={k:dict(type="string",pattern=f"^[01]{{{len(ts)}}}$") for k,ts in blocks.items()})
                    jobs[model].append(dict(key=key,prompt=prompt,schema=schema,system=SYSTEM))
                    mapping[model][key] = [uid,m,blocks]
    for model in ARMS:
        assert sum(len(ts) for uid,m,blocks in mapping[model].values() for ts in blocks.values()) == 41777
        content = "".join(json.dumps(j)+"\n" for j in jobs[model])
        path = WORK/(model+"-jobs.jsonl")
        if path.exists() and content != path.read_text():
            raise ValueError("Existing queue differs")
        path.write_text(content)
        dump(WORK/(model+"-map.json"),mapping[model])
        print(model,len(jobs[model]),flush=True)


def encode(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"))


def read_predictions(model, rows):
    jobs = {j["key"]:j for j in map(json.loads,(WORK/(model+"-jobs.jsonl")).read_text().splitlines())}
    mapping = study.read(WORK/(model+"-map.json"))
    if {r["key"] for r in rows} != jobs.keys() or len(rows)!=len(jobs):
        raise ValueError("Incomplete or duplicate model responses")
    predicted = defaultdict(dict)
    for r in rows:
        job = jobs[r["key"]]
        signature = hashlib.sha256(encode([r["runtime"],SYSTEM,encode(job["prompt"]),job["schema"]]).encode()).hexdigest()
        if signature != r["signature"]:
            raise ValueError("Model receipt and prompt differ")
        uid,m,blocks = mapping[r["key"]]
        assert job["schema"]["properties"].keys() == blocks.keys() == r["answer"].keys()
        for key, tests in blocks.items():
            bits = r["answer"][key]
            assert re.fullmatch(f"[01]{{{len(tests)}}}",bits)
            for t,b in zip(tests,bits,strict=True):
                if (m,t) in predicted[uid]:
                    raise ValueError("Overlapping test packets")
                predicted[uid][m,t] = b=="1"
    return predicted


def score(model, export):
    bundle = HERE/(model+"-direct-receipts.json.gz")
    if export:
        rows = [json.loads(line) for line in (WORK/(model+".jsonl")).read_text().splitlines()]
        # Retain enough information to verify packet identities, decisions and cost.
        fields = ("key","answer","signature","runtime","input_tokens","output_tokens",
                  "batch_started_unix","batch_finished_unix","calls")
        rows = [{k:r[k] for k in fields} for r in sorted(rows,key=lambda r:r["key"])]
    else:
        rows = json.loads(gzip.decompress(bundle.read_bytes()))
    pred = read_predictions(model,rows)
    schedules = study.read(study.WORK/"schedules.json")
    native = json.loads(gzip.decompress((STUDY/"native.json.gz").read_bytes()))
    arm = ARMS[model]
    prior = study.read(HERE/"results.json")
    cases = {}
    for case in study.cases():
        uid = case["post"]
        _,_,parent,truth,_ = references(case)
        scheduled = schedules[uid][arm]
        rule = predict(parent,scheduled,native[uid][arm]["observations"])
        assert set(rule)==pred[uid].keys()
        counts = Counter(skipped=len(rule),scheduled=sum(map(len,scheduled.values())))
        for cell,(old,guess) in rule.items():
            target = kill(truth,*cell)
            if None in (old,target):
                continue
            model_value = pred[uid][cell]
            counts["scored"] += 1
            counts["kills"] += target
            counts["reuse_errors"] += old!=target
            counts["rule_errors"] += guess!=target
            counts["direct_errors"] += model_value!=target
            counts["corrected_reuse"] += old!=target and model_value==target
            counts["introduced_vs_reuse"] += old==target and model_value!=target
            for name, value in (("reuse",old),("rule",guess),("direct",model_value)):
                counts[name+"_false_kills"] += value and not target
                counts[name+"_missed_kills"] += target and not value
        old = prior["commits"][uid][arm]
        assert (counts["reuse_errors"],counts["rule_errors"],counts["scored"]) == (old["reuse_errors"],old["prediction_errors"],old["scored"])
        cases[uid] = counts
    total = Counter()
    for c in cases.values():
        total.update(c)
    assert (len(cases),total["skipped"],total["scheduled"]) == (20,41777,14038)
    costs = {"requests":len(rows),"input_tokens":sum(r["input_tokens"] for r in rows),
             "output_tokens":sum(r["output_tokens"] for r in rows),
             "inference_span_s":max(r["batch_finished_unix"] for r in rows)-min(r["batch_started_unix"] for r in rows)}
    result = dict(commits=cases,total=total,cost=costs)
    if export:
        bundle.write_bytes(gzip.compress(encode(rows).encode(),mtime=0))
        dump(HERE/(model+"-direct-results.json"),result)
    elif result != study.read(HERE/(model+"-direct-results.json")):
        raise ValueError("Replay changed")
    print(model,dict(total),costs,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["prepare","export","verify"])
    parser.add_argument("--model",choices=list(ARMS))
    args = parser.parse_args()
    if args.stage=="prepare":
        prepare()
    else:
        for selected_model in ([args.model] if args.model else ARMS):
            score(selected_model,args.stage=="export")
