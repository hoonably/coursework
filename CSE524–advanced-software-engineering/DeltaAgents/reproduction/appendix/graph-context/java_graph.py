"""Build revision-wide JVM dependence graphs for the frozen Commons CLI and CSV cases.

Requires an OpenJDK 17 JDK (JAVA_HOME or the project's local pinned JDK). Never reads
test results or mutant labels. Method IDs include class and descriptor for overloads.
"""
import argparse
import concurrent.futures
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / ".local/datasets/mutation-selection"
GRAPH_ROOT = DATA / "graph-50/graphs"
JAVA_SOURCE = HERE / "java/BytecodeGraph.java"
PACKAGES = ("", ".tree", ".tree.analysis")
EXPORTS = [f"--add-exports=java.base/jdk.internal.org.objectweb.asm{p}=ALL-UNNAMED" for p in PACKAGES]
PROJECTS = {"commons-cli-expansion", "commons-csv-16"}


def run(cmd):
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({result.returncode}): {result.stderr.decode(errors='replace')[-4000:]}")
    return result.stdout


def jdk():
    local = DATA / "tools/jdk-17.0.12+7"
    jhome = Path(os.environ["JAVA_HOME"]) if "JAVA_HOME" in os.environ else local
    if not (jhome / "bin/javac").is_file() and shutil.which("javac"):
        jhome = Path(shutil.which("javac")).resolve().parents[1]
    if not (jhome / "bin/javac").is_file():
        raise RuntimeError("Set JAVA_HOME to an OpenJDK 17 JDK")
    return jhome / "bin"


def driver(bin_dir):
    version = run([bin_dir / "javac", "-version"])
    fingerprint = hashlib.sha256(JAVA_SOURCE.read_bytes() + version).hexdigest()[:20]
    cache = DATA / "graph-50/java-build" / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "compile.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (cache / "ready").exists():
            run([bin_dir / "javac", "-J-XX:ActiveProcessorCount=2", *EXPORTS, "-d", cache, JAVA_SOURCE])
            (cache / "ready").touch()
    return cache


def build_graph(repo, revision):
    repo = Path(repo).resolve()
    rev = run(["git", "-C", repo, "rev-parse", "--verify", f"{revision}^{{commit}}"]).decode().strip()
    layouts = ("src/main/java", "src/java")
    layout = next((p for p in layouts if run(["git", "-C", repo, "ls-tree", rev, "--", p]).strip()), None)
    if layout is None:
        raise ValueError(f"No production Java source tree in {repo}@{rev}")
    bin_dir = jdk()
    helper = driver(bin_dir)
    with tempfile.TemporaryDirectory(prefix="gdm-jvm-graph-") as temp:
        work = Path(temp)
        archive = run(["git", "-C", repo, "archive", rev, layout])
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(work, filter="data")
        src = work / layout
        files = sorted(src.rglob("*.java"))
        jars = sorted((ROOT / "datasets/commons-csv-16/benchmark/Csv/lib").rglob("*.jar"))
        classes = work / "classes"
        classes.mkdir()
        run([bin_dir / "javac", "-J-XX:ActiveProcessorCount=2", "-g", "-encoding", "UTF-8", "-proc:none",
             "-cp", os.pathsep.join(map(str,jars)), "-d", classes, *files])
        facts = run([bin_dir / "java", "-XX:ActiveProcessorCount=2", "-Xmx384m", *EXPORTS,
                     "-cp", helper, "BytecodeGraph", classes]).decode().splitlines()
        nodes = {}
        edges = []
        source_lines = {p.relative_to(src).as_posix(): p.read_text().splitlines() for p in files}
        for fact in facts:
            fields = fact.split("\t")
            if fields[0] == "N":
                _, uid, name, raw_line, function, virtual = fields
                line = int(raw_line)
                source = source_lines[name]
                if not 1 <= line <= len(source):
                    raise ValueError(f"Invalid LineNumberTable entry {uid} in {name}")
                nodes[uid] = {"file": f"{layout}/{name}", "line": line, "end_line": line,
                              "function": function, "text": source[line - 1].strip(), "virtual": virtual == "true"}
            elif fields[0] == "E":
                edges.append(fields[1:])
        if not nodes or any(a not in nodes or b not in nodes for a,b,_ in edges):
            raise ValueError(f"Incomplete JVM graph for {rev}")
        return {"meta": {"revision": rev, "extractor": "OpenJDK 17 ASM, javac -g, production sources only",
                         "source_files": len(files), "classes":len(list(classes.rglob("*.class"))),
                         "line_mapping": "Method-qualified LineNumberTable entries, no nearest-line imputation",
                         "data": "Operand stack and reaching local definitions; context-insensitive project dispatch and returns",
                         "control": "Normal-edge postdominance among instructions with a path to exit. Handlers separate."},
                "nodes": nodes, "edges": edges}


def write(graph, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name+".", delete=False) as tmp:
        tmp_name = tmp.name
        try:
            with gzip.GzipFile(fileobj=tmp,mode="wb",mtime=0,filename="") as gz:
                gz.write(json.dumps(graph,separators=(",",":"),ensure_ascii=False).encode())
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    os.replace(tmp_name,dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="Select a frozen case, e.g. Cli-38")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "datasets/cohort-50/manifest.json").read_text())
    cases = [c for c in manifest["cases"] if c["project"] in PROJECTS and (not args.case or c["case"] in args.case)]
    if not cases or args.case and set(args.case) - {c["case"] for c in cases}:
        parser.error("Unknown or non-Java case")
    def do(case, side):
        plan_path = DATA / "portable-50" / case["path"] / "plan.json"
        plan = json.loads(plan_path.read_text())
        repo = DATA / case["project"] / "source.git"
        dest = args.output / plan["post"] / f"{side}.json.gz"
        if args.force or not dest.is_file():
            write(build_graph(repo, plan[side]), dest)
        return case["case"], side, dest
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(do,c,side) for c in cases for side in ("post","pre")]
        for done in concurrent.futures.as_completed(futures):
            c,side,dest = done.result()
            print(c, side, dest, flush=True)


if __name__ == "__main__":
    main()
