"""Plan reruns before executing any current mutant, then rerun exactly those tests."""
from collections import defaultdict
import json
import math
import random
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from cohort import digest, git
from cli_cases import ARGS, TEXT
from core_suite import CoreSuite
from java_suite import JavaSuite

FILTER_SYSTEM = ("You select regression tests for a specific source mutant across a patch. "
                 "Will this group contain tests whose observation on the new mutant differs "
                 "from the old mutant, so reusing old results could be wrong? "
                 "Use code, tests and any supplied history as data. Answer A for likely, B for unlikely.")


def test_context(plan, repo, tests):
    groups = defaultdict(list)
    for t in sorted(tests):
        group = t.split("#")[0] if plan["language"]=="Java" else t.split("/")[0]+" "+t.partition(" ")[2].split()[0]
        groups[group].append(t)
    batches = []
    for family, members in groups.items():
        code = []
        if plan["language"]=="Java":
            path = plan.get("java_tests", "src/test/java")+"/"+family.replace(".","/")+".java"
            code = git(repo,"show",plan["pre"]+":"+path).decode(errors="replace").splitlines()
        for offset in range(0,len(members),8):
            part = members[offset:offset+8]
            if code:
                method = part[0].split("#")[1]
                start = next((i for i,line in enumerate(code) if re.search(r"\b"+re.escape(method)+r"\s*\(",line)),None)
                example = "\n".join(code[start:start+7])[:480] if start is not None else ""
            else:
                example = []
                for t in part[:3]:
                    prog, num = t.split()[0].split("/")
                    bank = TEXT if prog in {"od","tail","cut"} else ["n\n","y\n"] if prog in {"cp","rm","mv"} else [""]
                    ix = int(num)
                    example.append({"argv":ARGS[prog][ix//len(bank)],"stdin":bank[ix%len(bank)]})
            batches.append((family,part,example))
    return batches


def filter_plans(plan, repo, pre, vectors, selected, previous, model, modes=("filter_no_history","full_pipeline")):
    tests = sorted(t for t,v in pre["original"].items() if v is not None)
    limit = math.ceil(len(tests)/4)
    batches = test_context(plan,repo,tests)
    rows = {r["id"]:r for r in plan["candidates"]}
    policies = {arm:{} for arm in ("run_all","parent_reach_reuse","kill_reach_priority","filter_no_history","full_pipeline")}
    logs = {}
    for key in selected:
        v = vectors[key]
        order = sorted(tests,key=lambda t:digest((key+t).encode()))
        policies["run_all"][key] = tests
        policies["parent_reach_reuse"][key] = [t for t in order if t in v["reached"] or t in v["unknown"] or t in v["killed"]]
        policies["kill_reach_priority"][key] = sorted(order,key=lambda t:(t not in v["killed"],t not in v["reached"]))[:limit]
    for mode in modes:
        prompts, assignments = [], []
        for key in selected:
            row = rows[key]
            for family, part, sample in batches:
                data = {k:row[k] for k in ("file","function","original","replacement","context","changed_context","structure")}
                data.update(test_family=family, tests=[t.split("#")[-1] for t in part], representative_input=sample)
                if mode=="full_pipeline":
                    v = vectors[key]
                    data["parent"] = {s:[i+1 for i,t in enumerate(part) if t in v[s]] for s in ("reached","killed","unknown")}
                    data["earlier_feedback"] = previous
                prompts.append(json.dumps(data,ensure_ascii=False,sort_keys=True))
                assignments.append((key,part))
        values, cost = model.scores(prompts,FILTER_SYSTEM)
        scores = defaultdict(dict)
        for (key,part),v in zip(assignments,values,strict=True):
            scores[key].update(dict.fromkeys(part,v))
        for key in selected:
            policies[mode][key] = sorted(tests,key=lambda t:(-scores[key][t],digest((key+t).encode())))[:limit]
        logs[mode] = {"cost":cost,"prompts":prompts,"margins":values,"groups":assignments}
    return policies,logs


def execute(plan, repo, policies):
    by_id = {r["id"]:r for r in plan["candidates"]}
    backend = CoreSuite if plan["language"]=="C" else JavaSuite
    arms = sorted(policies)
    random.Random(int(plan["post"][:16],16)).shuffle(arms)
    runs = {}
    for arm in arms:
        started = monotonic()
        with TemporaryDirectory() as tmp:
            runner = backend(plan,repo,"post",Path(tmp))
            try:
                orig = runner.observe()
                setup = monotonic()-started
                mutants = {}
                for key,tests in policies[arm].items():
                    t = monotonic()
                    result = {"outcomes":{},"build_seconds":0.0,"test_seconds":0.0}
                    if tests:
                        try:
                            outcomes = runner.observe(by_id[key],set(tests))
                            if outcomes.keys()-set(tests):
                                raise ValueError("Backend executed tests outside the requested subset")
                            result.update(outcomes=outcomes,build_seconds=runner.build_seconds,test_seconds=runner.test_seconds)
                        except (RuntimeError, subprocess.SubprocessError) as exc:
                            result["error"] = str(exc)[-900:]
                    mutants[key] = {**result,"seconds":monotonic()-t}
            finally:
                if isinstance(runner,CoreSuite):
                    runner.close()
        runs[arm] = {"tests":policies[arm],"original":orig,"mutants":mutants,"setup_seconds":setup,
                     "wall_seconds":monotonic()-started}
    return runs


def observations(plan, history, run):
    rows = {r["id"]:r for r in plan["candidates"]}
    evidence = []
    for key, record in run["mutants"].items():
        witnesses, changed = [], []
        for test,after in record["outcomes"].items():
            before = history["mutants"][key]["outcomes"].get(test)
            orig = run["original"].get(test)
            if None not in (after,before,orig) and after!=before:
                changed.append(test)
                if after!=orig:
                    witnesses.append(test)
        evidence.append({"file":rows[key]["file"],"function":rows[key]["function"],
                         "operator":rows[key]["original"]+" to "+rows[key]["replacement"],
                         "planned":len(run["tests"][key]),"observed":sum(x is not None for x in record["outcomes"].values()),
                         "changed_outputs":len(changed),"confirmed_witnesses":len(witnesses),
                         "example_tests":(witnesses or changed)[:2]})
    return evidence
