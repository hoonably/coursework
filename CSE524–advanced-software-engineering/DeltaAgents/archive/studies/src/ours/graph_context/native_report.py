"""Archive decisions and native outcomes; regenerate the matched rolling comparison offline."""
import argparse
import gzip
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory

from native_run import CONTROL, ROOT, REPORT, checksum, proposal, read, save

from cli_cases import programs

ARCHIVE = REPORT / "native-receipts.json.gz"
METHODS = ("archived_local","compiler_paths")
MODELS = proposal.MODELS


def launcher_intervals(model, project):
    log = ROOT/f"{model}-{project}.log"
    return [json.loads(line)["started"] for line in log.read_text().splitlines() if line.startswith('{"started"')]


def pack_native():
    protocol = read(ROOT / "protocol.json")
    records = {}
    for model in MODELS:
        for method, directory in zip(METHODS, (CONTROL, ROOT)):
            rows = []
            for c in proposal.population():
                uid = c["post"]
                base = directory / model / c["project"]
                row = read(base / "completed" / (uid+".json"))
                memory = row["previous"]
                mode = "rolling" if memory else "grouped"
                rank = read(base/"ranking"/f"{uid}-{mode}.json")["order"]
                schedule = read(base/"filtering"/f"{uid}-rolling.json")["chosen"]
                receipt = read(base/"native"/(uid+".json"))
                if method == "compiler_paths":
                    native = receipt["run"]
                    locked = read(base/"native"/(uid+".decision.json"))
                    if (checksum(locked) != receipt["decision_sha"] or locked["tests"] != schedule
                            or locked["selected"] != rank[:proposal.CAP] or locked["previous"] != memory):
                        raise ValueError("Native decision receipt differs")
                else:
                    native = receipt["runs"]["full_pipeline"]
                    if receipt["decisions"]["full_pipeline"]!=schedule:
                        raise ValueError("Archived native decision receipt differs")
                if native["tests"]!=schedule:
                    raise ValueError("Executed schedule differs")
                model_receipts = {}
                retries = []
                invocation_starts = launcher_intervals(model,c["project"]) if method=="compiler_paths" else []
                stages = {"select":"rank/"+mode,"filter":"filter/rolling","feedback":"feedback"}
                for name, stage in stages.items():
                    files = sorted((base/"receipts"/uid/stage).glob("*.json"))
                    if not files:
                        raise ValueError("No model receipts at "+stage)
                    model_receipts[name] = [read(f) for f in files]
                    if invocation_starts:
                        result_path = {"select":base/"ranking"/f"{uid}-{mode}.json",
                                       "filter":base/"filtering"/f"{uid}-rolling.json",
                                       "feedback":base/"completed"/(uid+".json")}[name]
                        start = max(t for t in invocation_starts if t<=result_path.stat().st_mtime)
                        if any(f.stat().st_mtime<start for f in files):
                            retries.append(name)
                keep_native = {k:v for k,v in native.items() if k in ("tests","original","mutants","wall_seconds","setup_seconds")}
                row = {k:v for k,v in row.items() if k in ("post","project","case","date","candidates","previous",
                                                             "memory","context_seconds","feedback_time","feedback_evidence_sha")}
                chosen = read(base/"ranking"/f"{uid}-{mode}.json")
                chosen_f = read(base/"filtering"/f"{uid}-rolling.json")
                row.update(order=rank,native=keep_native,receipts=model_receipts,stages_reusing_prior_invocations=retries,
                           select_seconds=chosen["wall_seconds"],filter_seconds=chosen_f["cost"]["wall_seconds"])
                rows.append(row)
            records[model+"/"+method] = rows
    portable = dict(protocol_sha=checksum(protocol),models=records,schema=1)
    with NamedTemporaryFile(dir=REPORT,delete=False) as t:
        with gzip.GzipFile(fileobj=t,mode="wb",mtime=0) as out:
            out.write(proposal.encode(portable).encode())
    os.replace(t.name, ARCHIVE)


def summary(rows):
    def counts(key):
        return sum(x[key] for x in rows)
    return dict(commits=len(rows),candidates=counts("candidates"),confirmed=counts("confirmed"),
                hits={str(k):sum(sum(r<=k for r in x["relevant_ranks"]) for x in rows) for k in (5,10,20,50)},
                native={k:sum(x["native"][k] for x in rows) for k in rows[0]["native"]},
                costs={k:sum(x["costs"][k] for x in rows) for k in rows[0]["costs"]},
                median_seconds=median(x["costs"]["stage_seconds"] for x in rows))


class Replay:
    """Verify each historical model answer against the regenerated packet and schema."""
    def __init__(self, model, project, receipts):
        self.model, self.project, self.receipts = model, project, receipts

    def requests(self, prefix, system, jobs):
        stage = "select" if "/rank/" in prefix else "filter"
        items = self.receipts[stage]
        for (packet, schema), row in zip(jobs,items,strict=True):
            if checksum([self.model,system,packet,schema])!=row["signature"]:
                raise ValueError("Prompt, schema, order or earlier feedback changed at "+prefix)
            proposal.validate(schema,row["answer"])
        return items


def replay_decisions(model, c, row, plan, raw, graph):
    # Use a private result path so rank_model/filter_model cannot hit a cached decision.
    original = proposal.ROOT
    try:
        with TemporaryDirectory() as tmp:
            proposal.ROOT = Path(tmp)
            replay = Replay(model,c["project"],row["receipts"])
            vectors = proposal.history_vectors(raw)
            cards = proposal.candidate_cards(c,plan)
            memory = row["previous"]
            mode = "rolling" if memory else "grouped"
            rank = proposal.rank_model(replay,c,plan,cards,vectors,mode,memory,compiler_paths=graph)
            if rank["order"]!=row["order"]:
                raise ValueError("Archived ranking cannot be reproduced")
            if graph is not None:
                cards = {k:{**v, "compiler_paths":graph[k]} for k,v in cards.items()}
            tests = sorted(t for t,v in raw["original"].items() if v is not None)
            groups = proposal.test_context(plan,proposal.repo_for(c),tests)
            schedule,_ = proposal.filter_model(replay,c,cards,groups,vectors,rank["order"][:proposal.CAP],"rolling",memory)
            if schedule!=row["native"]["tests"]:
                raise ValueError("Archived filter schedule cannot be reproduced")
    finally:
        proposal.ROOT = original


def audit_record(row, c, plan, raw, pre, post, truth, *, observations):
    ids = {r["id"] for r in plan["candidates"]}
    order = row["order"]
    if len(order)!=len(ids) or set(order)!=ids:
        raise ValueError("Ranking is not a permutation of this commit's candidates")
    native = row["native"]
    keys = set(order[:proposal.CAP])
    tests = sorted(t for t,v in raw["original"].items() if v is not None)
    budget = (len(tests)+3)//4
    if set(native["mutants"]) != keys or set(native["tests"])!=keys or any(
            len(ts)!=budget or len(set(ts))!=budget or set(ts)-set(tests) for ts in native["tests"].values()):
        raise ValueError("Native decisions violate frozen budget")
    stats = proposal.score_filters(pre,post,native)
    stats["mutant_build_or_test_errors"] = sum("error" in m for m in native["mutants"].values())
    feedback = row["receipts"]["feedback"]
    if len(feedback)!=1:
        raise ValueError("Expected one feedback decision")
    expected = dict(post=c["post"],date=int(c["date"]),summary=feedback[0]["answer"]["summary"][:1000],
                    observed_mutants=len(observations),observed_pairs=sum(x["observed"] for x in observations),
                    witness_pairs=sum(x["confirmed_witnesses"] for x in observations))
    if (row["memory"]!=expected or ("feedback_evidence_sha" in row and
            row["feedback_evidence_sha"]!=checksum(observations))):
        raise ValueError("Feedback does not match actual scheduled execution")
    costs = dict(context_seconds=row["context_seconds"],select_seconds=row["select_seconds"],
                 filter_seconds=row["filter_seconds"],native_seconds=native["wall_seconds"],
                 feedback_seconds=row["feedback_time"])
    costs["stage_seconds"] = sum(costs.values())
    costs["model_and_native_seconds"] = costs["stage_seconds"] - costs["context_seconds"]
    for stage,receipts in row["receipts"].items():
        for name in ("input_tokens","output_tokens","calls","seconds"):
            label = "successful_request_seconds" if name=="seconds" else name
            costs[stage+"_"+label] = sum(r["usage"][name] for r in receipts)
    costs["stages_reusing_prior_invocations"] = len(row["stages_reusing_prior_invocations"])
    positions = [i for i,k in enumerate(order,1) if truth[k]["relevant"] is True]
    selected_positive = sorted(k for k in keys if truth[k]["relevant"] is True)
    # Count mutant identities, deduplicating multiple witness tests on the same mutant.
    witnessed = sorted(k for k in selected_positive if proposal.score_filters(pre,post,
        {**native,"mutants":{k:native["mutants"][k]}})["relevant_observed"])
    if len(witnessed)!=stats["relevant_observed"] or len(selected_positive)!=stats["relevant_selected"]:
        raise ValueError("Identity-level detections differ from aggregate metrics")
    return dict(post=c["post"],project=c["project"],case=c["case"],candidates=len(ids),
                confirmed=len(positions),relevant_ranks=positions,selected_positive=selected_positive,
                witnessed=witnessed,native=stats,costs=costs)


def report():
    protocol = read(REPORT/"native-registration.json")
    with gzip.open(ARCHIVE,"rt") as stream:
        packed = json.load(stream)
    if packed["protocol_sha"] != checksum(protocol):
        raise ValueError("Public archive/protocol mismatch")
    cases = proposal.population()
    refs = {c["post"]:proposal.references(c) for c in cases}
    by_id = {c["post"]:c for c in cases}
    with gzip.open(REPORT/"graph-evidence.json.gz","rt") as handle:
        graphs = json.load(handle)
    if checksum(graphs)!=protocol["graph_sha"]:
        raise ValueError("Graph evidence does not match native freeze")
    result = {}
    for key,rows in packed["models"].items():
        model, method = key.split("/")
        history = {}
        checked = []
        for row in sorted(rows,key=lambda r:(r["project"],r["date"],r["post"])):
            c = by_id[row["post"]]
            if row["project"] != c["project"] or row["date"]!=c["date"]:
                raise ValueError("Case identity changed")
            past = history.setdefault(row["project"],[])
            prev = [x for x in past if x["date"]<row["date"]][-proposal.KEEP:]
            if prev != row["previous"]:
                raise ValueError("Feedback chronology broken")
            # The signed request binds order. A fresh run iterates mutants in selection order;
            # a resumed native JSON iterates them in key order because save() sorts object keys.
            plan, raw, *_ = refs[c["post"]]
            native = row["native"]
            schema = dict(type="object",properties={"summary":{"type":"string"}},required=["summary"],additionalProperties=False)
            fresh_mutants = native["mutants"]
            if plan["language"] == "C":
                # CoreSuite executes programs in fixture order (rm,mv or cp,mv,install).
                # Within each program CLI test IDs enumerate the input bank in numeric order.
                positions = {p:i for i,p in enumerate(programs(plan))}
                def fixture_key(test):
                    prog, rest = test.split("/",1)
                    return positions[prog], int(rest.split()[0])
                fresh_mutants = {k:{**m, "outcomes":dict(sorted(m["outcomes"].items(),
                                key=lambda t:fixture_key(t[0])))} for k,m in fresh_mutants.items()}
            alternatives = [(fresh_mutants,row["order"][:proposal.CAP]), (native["mutants"],row["order"][:proposal.CAP]),
                            (native["mutants"],sorted(native["mutants"]))]
            for mutants,seq in alternatives:
                ordered_native = dict(native,mutants={k:mutants[k] for k in seq})
                observations = proposal.observations(plan,raw,ordered_native)
                signature = checksum([model,proposal.FEEDBACK,dict(execution=observations),schema])
                if row["receipts"]["feedback"][0]["signature"]==signature:
                    break
            else:
                raise ValueError("Feedback request signature differs for "+model+"/"+method+"/"+c["post"])
            replay_decisions(model,c,row,plan,raw,graphs[c["post"]] if method=="compiler_paths" else None)
            checked.append(audit_record(row,c,*refs[c["post"]],observations=observations))
            past.append(row["memory"])
        if {x["post"] for x in checked}!=set(by_id) or len(rows)!=50:
            raise ValueError("Incomplete dataset")
        result[key]=dict(all=summary(checked),projects={p:summary([x for x in checked if x["project"]==p])
                                                       for p in history},cases=checked)
        if method=="archived_local":
            old=read(proposal.OUTPUT/"results.json")["models"][model]["all"]
            for metric in ("scheduled","returned","relevant_selected","relevant_observed","bad_reuse","known_skipped"):
                assert result[key]["all"]["native"][metric]==old["reruns"]["full_pipeline"][metric]
            assert result[key]["all"]["hits"]==old["ranks"]["rolling"]["hits"]
    paired = {}
    if len(METHODS) == 2:
        for model in MODELS:
            to_ids = lambda arm,key: {(r["post"],k) for r in result[model+"/"+arm]["cases"] for k in r[key]}
            old_select = to_ids("archived_local","selected_positive")
            new_select = to_ids("compiler_paths","selected_positive")
            old_seen = to_ids("archived_local","witnessed")
            new_seen = to_ids("compiler_paths","witnessed")
            gain,loss = new_seen-old_seen,old_seen-new_seen
            paired[model] = dict(witnessed_by_both=len(new_seen & old_seen),
                newly_witnessed=len(gain), lost_witnesses=len(loss),
                gains_on_newly_selected=len(gain-old_select), gains_on_shared_selections=len(gain & old_select),
                losses_on_dropped_selections=len(loss-new_select), losses_on_shared_selections=len(loss & new_select))
    target=REPORT/"native-results.json"
    save(target,{"protocol_sha":checksum(protocol),"methods":result,"paired_detections":paired})
    columns = ["Model", "Context", "R@5", "R@10", "R@20", "R@50", "Witnessed / selected positives",
               "Returned / scheduled pairs", "Wrong reuse / known skipped", "Input / output tokens", "Stage time"]
    lines = ["# Native selection, test execution and feedback", "",
             "Coreutils 18 · Commons CSV 16 · Commons CLI 16. Recall uses all 76 confirmed relevant mutants. "
             "The native columns count detections reproduced by the selected tests. All 50 commits contribute to each row.", "",
             "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for model in MODELS:
        for method in METHODS:
            row = result[model+"/"+method]["all"]
            run, cost = row["native"], row["costs"]
            tokens = [sum(cost[s+"_"+k] for s in ("select","filter","feedback")) for k in ("input_tokens","output_tokens")]
            cells = ["Qwen3-8B" if model=="qwen8" else protocol["model_ids"][model], "Local" if method=="archived_local" else "Local + compiler path",
                     *[f'{row["hits"][str(k)]/row["confirmed"]:.1%}' for k in (5,10,20,50)],
                     f'{run["relevant_observed"]}/{run["relevant_selected"]}', f'{run["returned"]:,}/{run["scheduled"]:,}',
                     f'{run["bad_reuse"]:,}/{run["known_skipped"]:,}', f'{tokens[0]:,} / {tokens[1]:,}',
                     f'{cost["stage_seconds"]/60:.1f} min']
            lines.append("| "+" | ".join(cells)+" |")
    lines += ["", "Each arm chooses its own mutants, reruns its own tests and builds its own subsequent history. "
              "Differences therefore measure the complete policy. Stage time is the sum across commits and excludes "
              "model startup and graph compilation. See the protocol for the comparison and reproduction commands.", "",
              "[Protocol](native-protocol.md) · [Detailed results](native-results.json) · "
              "[Signed decisions and native observations](native-receipts.json.gz)", ""]
    (REPORT/"native.md").write_text("\n".join(lines))
    print(target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["archive","report"])
    args = parser.parse_args()
    if args.stage=="archive":
        pack_native()
    report()
