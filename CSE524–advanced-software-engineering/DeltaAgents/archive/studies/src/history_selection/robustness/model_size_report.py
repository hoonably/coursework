"""Score archived, model-blind ranking inputs against the original and alternate test banks."""
import csv
import gzip
import json
import tarfile

from model_size import ARCHIVE, CONTRACTS, HERE, MODE, MODELS, OUTPUT, budget, digest, folders, frozen_inputs, inputs, load, ranking, save, sha


def bank(experiment):
    folder = HERE/"results"/experiment
    archive = folder/"measurements.tar.gz"
    if sha(archive) != load(folder/"provenance.json")["evidence_sha256"]:
        raise ValueError("Changed external test outcomes")
    with tarfile.open(archive) as tar:
        return json.load(tar.extractfile("witnesses.json"))


def read_models():
    models = {}
    for method,(name,revision) in MODELS.items():
        with gzip.open(OUTPUT/(method+".json.gz")) as stream:
            j = json.load(stream)
        identity = j["identity"]
        if (identity["model"] != name or identity["revision"] != revision
                or identity["baseline"] != load(ARCHIVE/"provenance.json")["evidence_sha256"]
                or set(j["cases"]) != {str(f) for f in folders()}):
            raise ValueError("Incomplete model run: "+method)
        models[method] = j
    return models


def paired(a, b):
    return dict(win=sum(x>y for x,y in zip(a,b,strict=True)),tie=sum(x==y for x,y in zip(a,b,strict=True)),
                loss=sum(x<y for x,y in zip(a,b,strict=True)))


def main():
    root = frozen_inputs()
    models = read_models()
    core, java = bank("coreutils-holdout"), bank("csv-observability")
    rows = []
    for f in sorted(folders()):
        p = root/f
        plan, _, ids, groups, rule, sources, canon = inputs(p)
        k = budget(len(ids))
        phash = digest(json.dumps(sources[MODE]["prompts"][MODE],ensure_ascii=False).encode())
        old = load(p/"evaluation.json")["labels"]
        new = core[f.name] if f.parts[0]=="coreutils-18" else java[f.name]["fine"]
        if set(old) != set(ids) or set(new) != set(ids):
            raise ValueError("Mismatched label IDs")
        arms = {"rule":rule[:k], "xgboost":load(p/"xgboost.json")["selected"], "qwen8":canon[MODE][:k]}
        for method,j in models.items():
            receipt = j["cases"][str(f)]
            top = ranking(ids,receipt["margins"],groups)[:k]
            if receipt["post"] != plan["post"] or receipt["selected"] != top or receipt["prompt_sha256"] != phash:
                raise ValueError("Unmatched replay in "+str(f))
            arms[method] = top
        for name, chosen in arms.items():
            if len(set(chosen))!=k or set(chosen)-set(ids):
                raise ValueError("Selection budget mismatch")
            r = {"project":f.parts[0],"case":plan["case"],"post":plan["post"],"method":name,"selected":k}
            for label, values in (("old",old),("new",new)):
                r[label+"_hits"] = sum(values[key]["relevant"] is True for key in chosen)
                r[label+"_unknown"] = sum(values[key]["relevant"] is None for key in chosen)
            rows.append(r)
    with (OUTPUT/"commits.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for project, expected in (("coreutils-18",168),("commons-csv-16",100)):
        totals[project] = {}
        for m in ("rule","xgboost","qwen4","qwen8","qwen32","coder30","deepseek7"):
            selected = [r for r in rows if r["project"]==project and r["method"]==m]
            stats = {k:sum(r[k] for r in selected) for k in ("selected","old_hits","new_hits","old_unknown","new_unknown")}
            if stats["selected"] != expected:
                raise ValueError("Incomplete cohort")
            stats["new_commits_hit"] = sum(r["new_hits"]>0 for r in selected)
            for control in ("rule","qwen8"):
                baseline = [r for r in rows if r["project"]==project and r["method"]==control]
                stats["new_vs_"+control] = paired([r["new_hits"] for r in selected],[r["new_hits"] for r in baseline])
            totals[project][m] = stats
    existing = load(CONTRACTS/"test-choice-scores.json")
    scores = {"qwen8":{"with_patch":existing["model_actual_hits"],"no_patch":existing["no_patch_model_hits"]}}
    for m,j in models.items():
        tests = j["test_rankings"]["cases"]
        if set(tests) != {r["case"] for r in existing["results"]}:
            raise ValueError("Test cohort changed")
        scores[m] = {"with_patch":sum(tests[r["case"]]["chosen"] in r["target"] for r in existing["results"]),
                     "no_patch":sum(tests[r["case"]]["no_patch"] in r["target"] for r in existing["results"])}
    costs = {m: {"scoring_seconds":sum(r["cost"]["seconds"] for r in j["cases"].values()),
                 "input_tokens":sum(r["cost"]["input_tokens"] for r in j["cases"].values()),
                 "model_load_seconds":j["hardware"]["load_seconds"]} for m,j in models.items()}
    summary = {"selection":totals,"test_choice":scores,"mutant_scoring_costs":costs}
    save(OUTPUT/"summary.json",summary)
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
