"""Compare frozen mutant and test rankings using the same inputs and budgets."""
import argparse
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import tempfile
from time import monotonic
from unittest.mock import patch

from experiment import ARCHIVE, CACHE, HERE, budget, digest, extract, folders, inputs, load, ranking, save, sha
from acquire import lock
import selection

MODELS = {
    "qwen4": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen32": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    "coder30": ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"),
    "deepseek7": ("deepseek-ai/deepseek-coder-6.7b-instruct", "e5d64addd26a6a1db0f9b863abf6ee3141936807"),
}
MODE = "rolling_groups"
OUTPUT = HERE/"results/model-comparison"
CONTRACTS = HERE/"results/functional-contracts"
WORK = CACHE/"model-comparison"


def frozen_inputs():
    baseline = load(ARCHIVE/"provenance.json")["evidence_sha256"]
    if sha(ARCHIVE/"observations.tar.gz") != baseline:
        raise ValueError("Corrupt baseline")
    target = WORK/baseline
    with lock(WORK/"extract.lock"):
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=WORK) as temp:
                staging = Path(temp)/"archive"
                staging.mkdir()
                extract(staging)
                staging.rename(target)
    return target


def test_rankings(model):
    receipt = load(CONTRACTS/"test-choices.json")
    cards_file = HERE/"contracts/cases.json"
    if sha(cards_file) != receipt["cases_sha256"]:
        raise ValueError("Test menu changed")
    cards = {p+"/"+r["name"]: {"command":p, **r} for p,rows in load(cards_file).items() for r in rows}
    names = sorted(cards)
    context = {"commit_message":"", "production_diff":""}
    def prompts(context, names):
        return [json.dumps({**context,"test":cards[name]},sort_keys=True) for name in names]
    values, cost = model.scores(prompts(context,names), receipt["system"])
    empty = dict(zip(names, values, strict=True))
    cases = {}
    for row in receipt["choices"]:
        menu = row["test_menu"]
        matched = [name for name in cards if name in menu]
        # The original per-command order is the native card declaration order.
        if set(matched) != set(menu):
            raise ValueError("Test menu mismatch")
        values, run = model.scores(prompts(row["context"],matched), receipt["system"])
        margins = dict(zip(matched,values,strict=True))
        if not all(math.isfinite(x) for x in [*empty.values(), *values]):
            raise ValueError("Nonfinite card score")
        cases[row["case"]] = {"margins":margins,"cost":run,
            "chosen":min(menu,key=lambda k:(-margins[k],k)),
            "no_patch":min(menu,key=lambda k:(-empty[k],k))}
    return {"no_patch_margins":empty,"no_patch_cost":cost,"cases":cases}


def run(name):
    import transformers
    root = frozen_inputs()
    identity = {"model":MODELS[name][0],"revision":MODELS[name][1],"runner_sha256":sha(Path(__file__)),
                "scorer_sha256":sha(HERE/"selection.py"),"baseline":root.name,
                "test_context_sha256":sha(CONTRACTS/"test-choices.json"),"mutant_batch":8,"test_batch":2}
    key = digest(json.dumps(identity, sort_keys=True).encode())
    checkpoints = WORK/name/key
    with lock(checkpoints/"run.lock"):
        start = monotonic()
        timestamp = datetime.now(timezone.utc).isoformat()
        with patch.multiple(selection,MODEL=MODELS[name][0],REVISION=MODELS[name][1]):
            model = selection.Model("cuda:0", 8)
        if model.tokenizer.pad_token_id is None:
            model.tokenizer.pad_token = model.tokenizer.eos_token
        example = model.tokenizer.apply_chat_template([{"role":"system","content":selection.SYSTEM},
            {"role":"user","content":"CASE_INPUT"}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if selection.SYSTEM not in example or "CASE_INPUT" not in example:
            raise ValueError("Chat template omitted experiment instructions")
        init = {"started":timestamp,"load_seconds":monotonic()-start,"gpu":model.torch.cuda.get_device_name(),
                "torch":str(model.torch.__version__),"transformers":transformers.__version__,"answer_tokens":model.options,
                "dtype":str(model.model.dtype),"template_example":example}
        cases = {}
        for f in sorted(folders()):
            path = checkpoints/f/"scores.json"
            if not path.is_file():
                plan, _, ids, groups, _, sources, _ = inputs(root/f)
                raw = sources[MODE]["prompts"][MODE]
                vals, cost = model.scores(raw)
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError("Nonfinite mutant score")
                margins = dict(zip(ids, vals, strict=True))
                top = ranking(ids,margins,groups)[:budget(len(ids))]
                save(path,{"case":plan["case"],"post":plan["post"],"candidate_count":len(ids),"selected":top,
                           "cost":cost,"margins":margins,"prompt_sha256":digest(json.dumps(raw,ensure_ascii=False).encode())})
            cases[str(f)] = load(path)
            print(name, f, len(cases), flush=True)
        model.batch_size = 2
        checks = test_rankings(model)
        output = {"identity":identity, "hardware":init,"elapsed_seconds":monotonic()-start,
                  "cases":cases,"test_rankings":checks}
        OUTPUT.mkdir(parents=True,exist_ok=True)
        target = OUTPUT/(name+".json.gz")
        with tempfile.NamedTemporaryFile(dir=OUTPUT, delete=False) as temp:
            with gzip.GzipFile(fileobj=temp,mode="wb",mtime=0) as packed:
                packed.write(json.dumps(output,sort_keys=True, allow_nan=False).encode())
        Path(temp.name).replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    run(parser.parse_args().name)
