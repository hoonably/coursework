"""Package, validate and optionally rebuild the 50-commit compiler graph extension."""
import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher, unified_diff
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "datasets/cohort-50"
CACHE = ROOT / ".local/datasets/mutation-selection"
REPORT = ROOT / "docs/final-evaluation/graph-50"
ARCHIVE = DATA / "compiler-graphs.tar.gz"
GRAPH_CACHE = CACHE / "graph-50/graphs"
REPO_DATA = {"coreutils-18":"coreutils-18", "commons-csv-16":"commons-csv-16",
             "commons-cli-expansion":"commons-cli-16"}
NAMES = {"coreutils-18":"Coreutils", "commons-csv-16":"Commons CSV", "commons-cli-expansion":"Commons CLI"}
DEP = {"call","return","argument","result","control","data"}
FLOW = {"cfg","cfg_exception","call","return"}
DOWN = {"call","argument"}
UP = {"return","result"}
KNOWN = ("same_compiled_location","dependency_or_call","control_flow","no_path_within_12","no_mapped_edit","unmapped_site")
SUBSTITUTIONS = {"==":"!=", "!=":"==", "<":"<=", ">":">=", "<=":"<", ">=":">", "&&":"||", "||":"&&"}
EXAMPLE = ("Cli-38","a06706d227c99d27","post")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()


def save_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    temp.replace(path)


def manifest():
    return json.loads((DATA / "manifest.json").read_bytes())


def rebuild(jobs, record=False):
    """Run the two production pipelines serially; discard rebuilt graphs after comparison."""
    stages = [
        ("Coreutils", "c_build.py", "--jobs", "coreutils-18"),
        ("Commons CLI + CSV", "java_graph.py", "--workers", None),
    ]
    result = {"workers_per_stage": jobs, "stages":{}}
    with TemporaryDirectory(prefix="gdm-compiler-rebuild-") as tmp, tarfile.open(ARCHIVE) as frozen_archive:
        out = Path(tmp)
        compared = {}
        for stage, script, worker_flag, project in stages:
            cmd = [sys.executable, HERE/script, worker_flag,str(jobs),"--output",out]
            start = perf_counter()
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            seconds = perf_counter()-start
            sizes = []
            for case in manifest()["cases"]:
                if (case["project"] == "coreutils-18") != (project is not None):
                    continue
                for side in ("pre","post"):
                    name = f'{case["post"]}/{side}.json.gz'
                    rebuilt = json.loads(gzip.decompress((out/name).read_bytes()))
                    frozen = json.loads(gzip.decompress(frozen_archive.extractfile(name).read()))
                    require(rebuilt == frozen,f"Compiler rebuild changed {name}")
                    compared[name] = sha(canonical(rebuilt))
                    sizes.append(len(rebuilt["nodes"]))
            result["stages"][stage] = {"wall_seconds":round(seconds,3),"matched_graphs":len(sizes)}
            print(stage, result["stages"][stage], flush=True)
        require(len(compared)==100,"Incomplete rebuild")
        result["canonical_collection_sha256"] = sha(canonical(compared))
        result["timing_scope"] = ("Per-stage wall time for extraction commands, including source export, subject compilation, "
                                  "graph derivation and gzip writes. Frozen-source repos, the configured C image and "
                                  "compiled Java helper were already available. Stages ran sequentially.")
        if record:
            save_json(REPORT/"coverage-rebuild.json",result)
        print(json.dumps(result,indent=2))


def put_tar(tar, name, data):
    info = tarfile.TarInfo(name)
    info.mode, info.size, info.mtime = 0o644, len(data), 0
    tar.addfile(info,io.BytesIO(data))


def pack():
    index = {}
    temp = ARCHIVE.with_suffix(".tmp")
    try:
        with temp.open("wb") as raw, gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as gz, \
                tarfile.open(fileobj=gz,mode="w|",format=tarfile.USTAR_FORMAT) as tar:
            for case in sorted(manifest()["cases"], key=lambda c:c["post"]):
                for side in ("pre","post"):
                    name = f'{case["post"]}/{side}.json.gz'
                    blob = (GRAPH_CACHE/name).read_bytes()
                    graph = json.loads(gzip.decompress(blob))
                    index[name] = dict(compressed_sha256=sha(blob),canonical_sha256=sha(canonical(graph)),
                                       revision=graph["meta"]["revision"])
                    put_tar(tar,name,blob)
            require(len(index)==100,"Require 50 complete revision pairs")
            put_tar(tar,"manifest.json",canonical(index))
        temp.replace(ARCHIVE)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Stored {len(index)} graphs in {ARCHIVE}",flush=True)


def git(repo,*args):
    return subprocess.check_output(["git","--git-dir",str(repo),*args])


def prepare_sources():
    # Only materialize the three source archives. No observation/outcome verification is needed.
    sys.path.insert(0,str(ROOT/"datasets"))
    import setup_50
    repos = {}
    for project,dataset in REPO_DATA.items():
        repos[project] = CACHE/project/"source.git"
        setup_50.install_repo(ROOT/"datasets"/dataset,repos[project])
    return repos


def diff_and_locations(plan, repo, cards):
    old, new = plan["pre"],plan["post"]
    prefix,ext = ("src/",".c") if plan["language"]=="C" else (plan.get("java_source","src/main/java")+"/",".java")
    changed = git(repo,"diff","--no-renames","--name-only","--diff-filter=M",old,new).decode().splitlines()
    paths = sorted(p for p in changed if p.startswith(prefix) and p.endswith(ext))
    edits = {"pre":set(),"post":set()}
    contents = {}
    diffs = []
    for path in paths:
        for side in edits:
            contents[side,path] = git(repo,"show",plan[side]+":"+path)
        parent, child = ([x.decode(errors="replace") for x in contents[s,path].split(b"\n")] for s in edits)
        if parent==child:
            continue
        patch = list(unified_diff(parent,child,n=2,lineterm=""))[2:]
        diffs.append({"file":path,"diff":"\n".join(patch)})
        for tag,a,b,c,d in SequenceMatcher(None,parent,child).get_opcodes():
            if tag != "equal":
                edits["pre"].update((path,l+1) for l in range(a,b))
                edits["post"].update((path,l+1) for l in range(c,d))
    require(diffs==plan["diffs"],f"Git production diffs differ for {new}")
    sites = {"pre":{},"post":{}}
    for c in plan["candidates"]:
        uid,path,orig = c["id"],c["file"],c["original"]
        card = cards[uid]
        require((path,orig,SUBSTITUTIONS[orig])==(card["file"],card["original"],card["replacement"]) and
                c["replacement"]==card["replacement"],f"Operator mismatch: {new} {uid}")
        for side, field in [("pre","before"),("post","after")]:
            data=contents[side,path]
            offset=c[field+"_byte"]
            require(data[offset:offset+len(orig)]==orig.encode(),f"Offset mismatch: {new} {side} {uid}")
            line=data.count(b"\n",0,offset)+1
            col=offset-(data.rfind(b"\n",0,offset)+1)
            require((line,col)==(card[field]["anchor"],card[field]["column"]) and col==c["column"],
                    f"Signed card anchor differs: {new} {side} {uid}")
            if side=="post":
                require(line==c["line"] and sha(f"{new}/{path}/{line}/{col}/{orig}".encode())[:16]==uid,
                        f"Frozen identity differs: {new} {uid}")
            require(uid not in sites[side],f"Duplicate {uid}")
            sites[side][uid]=(path,line)
    return edits,sites


def shortest_fields(edges, seeds):
    # Independent from the slice implementation. Advance a frontier one budget unit;
    # compute reachability before any descent and after the first descent separately.
    fields = {}
    for mode,kinds in [("dependency_or_call",DEP),("control_flow",FLOW)]:
        for direction in ("edit","site"):
            forward = direction=="edit"
            drop, rise = (DOWN,UP) if forward else (UP,DOWN)
            adjacency = defaultdict(list)
            for a,b,k in edges:
                if k in kinds:
                    u,v = (a,b) if forward else (b,a)
                    adjacency[u].append((v, k in drop,k in rise))
            front = {(s,False) for s in seeds}
            visited = set(front)
            dist = {s:0 for s in seeds}
            for depth in range(1,13):
                next_front = set()
                for u,descended in front:
                    for v,down,up in adjacency[u]:
                        if not (up and descended):
                            state = (v,down or descended)
                            if state not in visited:
                                next_front.add(state)
                                dist.setdefault(v,depth)
                if not next_front:
                    break
                front = next_front
                visited.update(front)
            fields[mode,direction]=dist
    return fields


def expected_prediction(site_nodes,seeds,fields):
    if not site_nodes:
        return "unmapped_site",None,None
    if not seeds:
        return "no_mapped_edit",None,None
    for mode in ("dependency_or_call","control_flow"):
        results=[(fields[mode,d][s],d) for d in ("edit","site") for s in site_nodes if s in fields[mode,d]]
        if results:
            length,direction=min(results)
            return mode if length else "same_compiled_location",length,direction
    return "no_path_within_12",None,None


def check_path(graph, proof, desc, locations, seeds, site, expected, edges):
    status,length,direction=expected
    require(desc["status"]==status,f"Independent path status differs: {expected}")
    if length is None:
        require(proof is None and set(desc)=={"status"},"Unexpected witness for absent path")
        return False
    require(proof is not None,"Missing path proof")
    ids=proof["nodes"]
    kinds=proof["edges"]
    require(len(ids)==length+1 and len(kinds)==length and proof["from"]==direction,"Non-minimal or misdirected path")
    origin,target=(ids[0],ids[-1]) if direction=="edit" else (ids[-1],ids[0])
    require(origin in seeds and target in locations[site],"Witness must meet exact edit and operator lines")
    allowed=DEP if status in ("dependency_or_call","same_compiled_location") else FLOW
    descending=False
    for a,b,k in zip(ids,ids[1:],kinds):
        require((a,b,k) in edges and k in allowed,"Witness uses an absent or out-of-class edge")
        require(not (descending and k in UP),"Return through an unpaired caller")
        descending |= k in DOWN
    nodes=graph["nodes"]
    displayed=[]
    previous=None
    for i in ids:
        n=nodes[i]
        here=(n["file"],n["function"])
        start=f"{Path(here[0]).name}/{here[1]}@" if here!=previous else ""
        displayed.append(f"{start}{n['line']}")
        previous=here
    require(desc=={"nodes":displayed,"from":direction,"edges":kinds,"status":status,
                   "edit_text":" ".join(nodes[origin]["text"].split())[:100]},
            "Signed evidence truncation, text or node display mismatch")
    return len({(nodes[i]["file"],nodes[i]["function"]) for i in ids})>1
def validate():
    import slices
    meta = manifest()
    repos = prepare_sources()
    evidence_path=REPORT/"graph-evidence.json.gz"
    signed=json.loads(gzip.decompress(evidence_path.read_bytes()))
    cards=json.loads(gzip.decompress((ROOT/"docs/final-evaluation/sol-rip-50/inputs.json.gz").read_bytes()))
    require(set(signed)==set(cards)=={c["post"] for c in meta["cases"]},"Cohort identity mismatch")
    observation_blob=DATA/meta["archive"]["path"]
    require(sha(observation_blob.read_bytes())==meta["archive"]["sha256"],"Observation-plan archive checksum differs")
    counters=defaultdict(Counter)
    proof_hashes={}
    sample=None
    with tarfile.open(ARCHIVE) as graphs, tarfile.open(observation_blob) as plans:
        index=json.load(graphs.extractfile("manifest.json"))
        expected={f'{c["post"]}/{side}.json.gz' for c in meta["cases"] for side in ("pre","post")}
        require(set(index)==expected and len(graphs.getmembers())==len(expected)+1 and
                {m.name for m in graphs.getmembers()}==expected|{"manifest.json"} and
                all(m.isfile() for m in graphs.getmembers()),"Unexpected graph archive layout")
        for case in meta["cases"]:
            post=case["post"]
            name=case["case"]
            project=case["project"]
            repo=repos[project]
            count=counters[project]
            plan=json.load(plans.extractfile(case["path"]+"/plan.json"))
            require((post,project)==(plan["post"],plan["project"]),"Plan provenance differs")
            ids={r["id"] for r in plan["candidates"]}
            require(ids==set(signed[post])==set(cards[post]["cards"]) and len(ids)==case["size"],"Candidate universe differs")
            edits,sites=diff_and_locations(plan,repo,cards[post]["cards"])
            require(set(sites["pre"])==set(sites["post"])==ids,"Missing paired site")
            count["commits"]+=1
            count["candidates"]+=len(ids)
            mapped_both=set(ids)
            paths_either=set()
            dependency_either=set()
            case_proofs=defaultdict(dict)
            for side in ("pre","post"):
                archive_name=f"{post}/{side}.json.gz"
                packed=graphs.extractfile(archive_name).read()
                graph=json.loads(gzip.decompress(packed))
                require(index[archive_name]==dict(revision=plan[side],compressed_sha256=sha(packed),
                      canonical_sha256=sha(canonical(graph))) and graph["meta"]["revision"]==plan[side],
                      f"Graph checksum or revision differs for {archive_name}")
                edges={tuple(e) for e in graph["edges"]}
                nodes=graph["nodes"]
                require(len(edges)==len(graph["edges"]) and all(a in nodes and b in nodes and k in DEP|FLOW
                        for a,b,k in edges),"Dangling or unknown raw edge")
                locations=defaultdict(set)
                sources={}
                for uid,n in nodes.items():
                    if n["line"]<=0:
                        continue
                    f=n["file"]
                    if f not in sources:
                        sources[f]=git(repo,"show",plan[side]+":"+f).decode(errors="replace").splitlines()
                    require(sources[f][n["line"]-1].strip()==n["text"] and n["end_line"]==n["line"],
                            f"Graph source text does not match {archive_name}: {uid}")
                    if not n.get("virtual"):
                        locations[f,n["line"]].add(uid)
                seeds=set().union(*(locations.get(x,set()) for x in edits[side]))
                count[side+"_edit_lines"]+=len(edits[side])
                count[side+"_mapped_edit_lines"]+=sum(bool(locations.get(x)) for x in edits[side])
                fields=shortest_fields(edges,seeds)
                producer=slices.Revision(graph,edits[side])
                for uid in sorted(ids):
                    site=sites[side][uid]
                    status=expected_prediction(locations.get(site,set()),seeds,fields)
                    desc,proof=producer.project(*site)
                    require(signed[post][uid][side]==desc,f"Public model evidence differs for {post}/{uid}/{side}")
                    cross=check_path(graph,proof,desc,locations,seeds,site,status,edges)
                    count[side+"_"+status[0]]+=1
                    if status[0]=="unmapped_site":
                        mapped_both.discard(uid)
                    if proof:
                        case_proofs[uid][side]=proof
                        paths_either.add(uid)
                        count[side+"_path"]+=1
                        count[side+"_cross_function"]+=int(cross)
                        count[side+"_path_edge_steps"]+=len(proof["edges"])
                    if status[0]=="dependency_or_call":
                        dependency_either.add(uid)
                    if (name,uid,side)==EXAMPLE:
                        require(proof is not None,"Named example lost its path")
                        sample=dict(case=name,post=post,id=uid,side=side,source=desc["from"],status=desc["status"],
                                    edges=proof["edges"],nodes=[{k:nodes[i][k] for k in ("file","line","function","text")}
                                                               for i in proof["nodes"]])
                count["graphs"]+=1
            count["both_site_mapped"]+=len(mapped_both)
            count["either_path"]+=len(paths_either)
            count["either_dependency_or_call"]+=len(dependency_either)
            proof_hashes[post]=sha(canonical(case_proofs))
    collection_sha=sha(canonical({p:v["canonical_sha256"] for p,v in index.items()}))
    require(sample and sum(c["candidates"] for c in counters.values())==4007,"Incorrect coverage")
    return dict(archive_sha256=sha(ARCHIVE.read_bytes()),archive_bytes=ARCHIVE.stat().st_size,
                canonical_collection_sha256=collection_sha,path_proofs_sha256=sha(canonical(proof_hashes)),
                signed_evidence_sha256=sha(evidence_path.read_bytes()),projects={p:dict(v) for p,v in counters.items()},
                example=sample)


def summarize(result,timing):
    require(result["canonical_collection_sha256"]==timing["canonical_collection_sha256"],"Rebuild checksum mismatch")
    projects=result["projects"]
    total=sum((Counter(c) for c in projects.values()),Counter())
    table=["| Project | Commits | Paired candidates | Site mapped on both revisions | Path on either revision |",
           "|---|---:|---:|---:|---:|"]
    stat=["| Project | Revision | Same compiled node | Dependency or call | Control flow | No path ≤12 | No mapped edit | Unmapped site | Cross-function paths |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for project,c in [*((NAMES[p],Counter(projects[p])) for p in NAMES),("All",total)]:
        table.append(f'| {project} | {c["commits"]:,} | {c["candidates"]:,} | {c["both_site_mapped"]:,} | {c["either_path"]:,} |')
        for side in ("pre","post"):
            stat.append("| "+ " | ".join([project,side,*[f'{c[side+"_"+s]:,}' for s in (*KNOWN,"cross_function")]])+" |")
    ex=result["example"]
    example=["| Line | Method | Source | Edge to next |","|---:|---|---|---|"]
    for i,node in enumerate(ex["nodes"]):
        fn=node["function"].split("#")[-1].split("(")[0]
        snippet=node["text"].replace("|","\\|")
        edge=ex["edges"][i] if i<len(ex["edges"]) else "—"
        example.append(f'| {node["line"]} | `{fn}` | `{snippet}` | {edge} |')
    text=f"""# Graph input coverage on the 50-commit cohort

The source-only audit checks all {total['candidates']:,} paired mutants ({2*total['candidates']:,} revision-level inputs). A mapped site means that the compiler assigned at least one graph node to the mutant's exact file and line. A path may begin at the edit or at the mutant. All edges then follow their declared direction.

{chr(10).join(table)}

## What the models could see

The six status columns partition each revision. Cross-function counts describe a subset of the paths. “No mapped edit” includes revisions with zero added or zero removed lines. The 12-edge bound and the call/return restriction can leave genuine relations outside the search.

{chr(10).join(stat)}

The auditor rebuilt the archived production diffs from Git blobs, checked both operator byte offsets, source coordinates and substitutions against the frozen cards, and matched every source-located graph node to its revision. It recomputed shortest reachability independently for all statuses. For each displayed path it checked the two anchored endpoints, every typed edge, direction, length, call/return ordering, and displayed source text against the public model input. It uses only the archived plans within the observations bundle and the signed source cards. The output measures input coverage.

## Reproduce Cli-38

For candidate `{ex['id']}` on the child revision, the changed return in `DefaultParser.java` reaches the mutant in `handleUnknownToken` through {len(ex['edges'])} edges. This is a possible static relation within the original program.

{chr(10).join(example)}

## Reproduce without a compiler

From the repository root, run `python3 src/ours/graph_context/graph_audit.py verify`. An independent run reproduced all 8,014 statuses from an empty source cache with only Git on the Python process PATH. The command opens the committed full-graph archive directly, materializes the pinned source repos if needed and compares the audit with `coverage.json`. The signed model-visible evidence is in `graph-evidence.json.gz`. Exact instruction-node witnesses are regenerated from the full graphs. Each revision has compressed and canonical SHA-256 digests in the archive manifest.

Full-graph archive SHA-256 is `{result['archive_sha256']}`. The digest over independently rebuilt canonical graphs is `{result['canonical_collection_sha256']}`.

## Compiler cost

A separate CPU-only rebuild used {timing['workers_per_stage']} workers per stage. Coreutils produced {timing['stages']['Coreutils']['matched_graphs']} graphs in {timing['stages']['Coreutils']['wall_seconds']:.3f} s. Commons CLI and CSV produced {timing['stages']['Commons CLI + CSV']['matched_graphs']} graphs in {timing['stages']['Commons CLI + CSV']['wall_seconds']:.3f} s. Stage times include export, subject compilation, graph extraction and writing. The pinned source repos, preconfigured C build image and Java helper were warm. All 100 parsed graphs equaled their frozen counterparts. For a compiler-equipped checkout, materialize the source repos and plans with `python3 datasets/setup_50.py`, prepare the extractor prerequisites, then run `python3 src/ours/graph_context/graph_audit.py rebuild --workers 4`.
"""
    return text


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=("pack","record","verify","rebuild"))
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--record-timing",action="store_true",help="Publish a new extraction timing receipt on rebuild")
    args=ap.parse_args()
    if args.command=="pack":
        pack()
    elif args.command=="rebuild":
        rebuild(args.workers,args.record_timing)
    else:
        result=validate()
        receipt=REPORT/"coverage.json"
        if args.command=="record":
            save_json(receipt,result)
            timing=json.loads((REPORT/"coverage-rebuild.json").read_bytes())
            (REPORT/"coverage.md").write_text(summarize(result,timing))
        else:
            require(result==json.loads(receipt.read_bytes()),"Published coverage or archive differs")
        print("Verified 50 commits, 100 revision graphs and all 8,014 candidate-side inputs.")


if __name__=="__main__":
    main()
