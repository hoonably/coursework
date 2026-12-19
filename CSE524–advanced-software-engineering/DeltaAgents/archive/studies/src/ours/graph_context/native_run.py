"""Rerun the frozen proposal's rolling selector, test filter, native execution and feedback."""
import argparse
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen_sweep"))
import run_proposal_50 as proposal
from cohort_data import read, save

CONTROL = proposal.ROOT
ROOT = proposal.ROOT = proposal.CACHE / "graph-50-rolling-v1"
REPORT = proposal.OUTPUT.parent / "graph-50"
PROJECTS = (*proposal.PROJECTS, proposal.CLI)


def checksum(value):
    return hashlib.sha256(proposal.encode(value).encode()).hexdigest()


def evidence(case):
    local = proposal.CACHE / "graph-50/evidence" / (case["post"] + ".json")
    if local.exists():
        return read(local)
    # Published paired code paths suffice for a fresh model run without the compiler cache.
    with gzip.open(REPORT/"graph-evidence.json.gz","rt") as stream:
        return json.load(stream)[case["post"]]


def inputs(case):
    directory = Path(case["path"])
    if not case.get("portable"):
        raise ValueError("Unpack the frozen portable-50 cohort first")
    return read(directory / "plan.json"), read(directory / "initial/pre.json")


def prepare():
    old = read(CONTROL / "protocol.json") if (CONTROL / "protocol.json").exists() else read(
        proposal.OUTPUT / "results.json")["protocol"]
    cases = proposal.population()
    locked = {c["post"]: c for c in old["cases"]}
    rows = []
    for c in cases:
        uid = c["post"]
        plan, raw = inputs(c)
        graph = evidence(c)
        ids = {r["id"] for r in plan["candidates"]}
        if set(graph) != ids or set(locked) != {x["post"] for x in cases}:
            raise ValueError("Frozen universe changed")
        if checksum(plan) != locked[uid]["plan_sha"]:
            raise ValueError(f"Historical plan differs for {uid}")
        # The portable archive strips timing and environment metadata. Check every
        # parent outcome / reach field used for prediction against the original run.
        original = (proposal.CACHE / "commons-cli-expansion/cases" / uid / "initial/pre.json"
                    if c["project"] == proposal.CLI else proposal.WORK / c["project"] / uid[:12] / "pre.json")
        if original.exists():
            unabridged = read(original)
            if (checksum(unabridged) != locked[uid]["parent_sha"] or raw["original"] != unabridged["original"]
                    or proposal.history_vectors(raw) != proposal.history_vectors(unabridged)
                    or any(x["outcomes"] != unabridged["mutants"][k]["outcomes"] for k,x in raw["mutants"].items())):
                raise ValueError(f"Parent observations differ for {uid}")
        rows.append(dict(post=uid, project=c["project"], date=c["date"], candidates=len(ids),
                         plan_sha=locked[uid]["plan_sha"], parent_sha=checksum(raw), archived_parent_sha=locked[uid]["parent_sha"],
                         graph_sha=checksum(graph)))
    protocol = dict(version=1, comparison="archived proposal-50-v1 rolling/full_pipeline",
                    selector_budget=proposal.CAP, filter_fraction=0.25, source_radius=proposal.RADIUS,
                    prior_summaries=proposal.KEEP, cases=rows,
                    model_ids=old["models"], graph_sha=checksum({c["post"]:evidence(c) for c in cases}),
                    inferencing="Only compiler_paths added to existing selection and filter cards; same system messages",
                    chronology="At most three strictly earlier same-project feedback summaries from this arm",
                    execution="Real native post-revision builds and scheduled tests, reference labels opened after feedback")
    if (ROOT / "protocol.json").exists() and read(ROOT / "protocol.json") != protocol:
        raise ValueError("Changed locked native protocol")
    save(ROOT / "protocol.json", protocol)
    save(REPORT / "native-registration.json", protocol)
    print("Frozen",len(rows),"project commits",protocol["graph_sha"],flush=True)


def one(engine, c, memory, spec):
    uid, project = c["post"], c["project"]
    basedir = ROOT / engine.model / project
    target = basedir / "completed" / (uid + ".json")
    if target.exists():
        record = read(target)
        if record["previous"] != memory or record["case_binding"] != checksum(spec):
            raise ValueError("Completed case or feedback changed")
        return record
    started = time.monotonic()
    plan, raw = inputs(c)
    paths = evidence(c)
    if any(checksum(x)!=spec[k] for x,k in [(plan,"plan_sha"),(raw,"parent_sha"),(paths,"graph_sha")]):
        raise ValueError("Frozen native input changed")
    repo = proposal.repo_for(c)
    cards = proposal.candidate_cards(c, plan)
    vectors = proposal.history_vectors(raw)
    tests = sorted(t for t,v in raw["original"].items() if v is not None)
    groups = proposal.test_context(plan, repo, tests)
    enriched = {k:{**v, "compiler_paths":paths[k]} for k,v in cards.items()}
    setup = time.monotonic() - started
    mode = "rolling" if memory else "grouped"
    rank = proposal.rank_model(engine,c,plan,cards,vectors,mode,memory,compiler_paths=paths)
    selected = rank["order"][:proposal.CAP]
    schedule, fc = proposal.filter_model(engine,c,enriched,groups,vectors,selected,"rolling",memory)
    decision = dict(selected=selected, tests=schedule, previous=memory, graph_sha=spec["graph_sha"])
    if set(selected)!=set(schedule) or any(len(set(ts))!=math.ceil(len(tests)/4)
                                           or set(ts)-set(tests) for ts in schedule.values()):
        raise ValueError("Filter coverage or registered rerun budget changed")
    frozen = basedir / "native" / (uid + ".decision.json")
    if frozen.exists() and read(frozen) != decision:
        raise ValueError("Resumed native decisions differ")
    save(frozen, decision)
    outfile = basedir / "native" / (uid + ".json")
    if outfile.exists():
        result = read(outfile)
        if result["decision_sha"] != checksum(decision):
            raise ValueError("Cached native run does not match the frozen decisions")
        native = result["run"]
    else:
        native = proposal.execute(plan,repo,{"full_pipeline":schedule})["full_pipeline"]
        save(outfile,dict(decision_sha=checksum(decision),run=native))
    observations = proposal.observations(plan,raw,native)
    schema = dict(type="object",properties={"summary":{"type":"string"}},required=["summary"],
                  additionalProperties=False)
    start = time.monotonic()
    feedback = engine.requests(f"{uid}/feedback",proposal.FEEDBACK,[(dict(execution=observations),schema)])[0]
    feedback_time = time.monotonic() - start
    summary = dict(post=uid,date=int(c["date"]),summary=feedback["answer"]["summary"][:1000],
                   observed_mutants=len(observations),observed_pairs=sum(x["observed"] for x in observations),
                   witness_pairs=sum(x["confirmed_witnesses"] for x in observations))
    # Current-commit evaluation data is first loaded here: after all decisions, reruns and feedback.
    _,_,pre,post,truth = proposal.references(c)
    metrics = proposal.score_filters(pre,post,native)
    rr = dict(positive_ranks=[i for i,k in enumerate(rank["order"],1) if truth[k]["relevant"] is True],
              unknown_top20=sum(truth[k]["relevant"] is None for k in selected),
              usage=rank["usage"],wall_seconds=rank["wall_seconds"])
    record = dict(post=uid,project=project,case=c["case"],date=int(c["date"]),candidates=c["size"],
                  previous=memory,memory=summary,case_binding=checksum(spec),decision_sha=checksum(decision),
                  context_seconds=setup,ranks={"rolling":rr},filter_costs={"full_pipeline":fc},
                  reruns={"full_pipeline":dict(metrics,wall_seconds=native["wall_seconds"],setup_seconds=native["setup_seconds"])},
                  feedback_usage=feedback["usage"],feedback_time=feedback_time,
                  selector_mode=mode,feedback_evidence_sha=checksum(observations))
    save(target,record)
    print(engine.model,project,c["case"],"complete",metrics["scheduled"],metrics["returned"],flush=True)
    return record


def run(model, project):
    if (proposal.JDK / "bin/java").is_file():
        os.environ.setdefault("JAVA_HOME", str(proposal.JDK))
    protocol = read(ROOT / "protocol.json")
    cases = sorted((c for c in proposal.population() if c["project"]==project),
                   key=lambda c:(int(c["date"]),c["post"]))
    specs = {r["post"]:r for r in protocol["cases"]}
    base = ROOT / model / project
    with proposal.lock(base / "project.lock"):
        if (base / "completion.json").exists():
            return
        engine = proposal.Engine(model,project)
        history = []
        started = time.time()
        for c in cases:
            memory = [x for x in history if x["date"] < int(c["date"])][-proposal.KEEP:]
            result = one(engine,c,memory,specs[c["post"]])
            history.append(result["memory"])
        save(base/"completion.json",dict(model=model,project=project,commits=len(history),
             protocol_sha=checksum(protocol),invocation_started=started,completed=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","run"])
    parser.add_argument("--model",choices=proposal.MODELS)
    parser.add_argument("--project",choices=PROJECTS)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.model and args.project:
        run(args.model,args.project)
    else:
        parser.error("run requires --model and --project")
