"""Compile the changed Coreutils translation units at pinned revisions in CoREBenchx."""
import argparse
import gzip
import json
import os
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".local/datasets/mutation-selection"


def git(repo, *args):
    return subprocess.check_output(["git", "--git-dir", str(repo), *args])


def make_dump_graph(plan, side, cache, rootfs):
    from c_gimple import Graph

    revision = plan[side]
    template = Path("/root/corerepo/coreutils") / plan["build_revision"][:8] / "coreutils"
    repo = cache / "coreutils-18/source.git"
    graph = Graph()
    # Request files from the code diff alone. No labels, test traces or mutant selections.
    changed = git(repo, "diff", "--no-renames", "--name-only", plan["pre"], plan["post"],
                  "--", "src", "lib").decode().splitlines()
    sources = [p for p in changed if p.endswith(".c") and git(repo, "ls-tree", revision, "--", p)]
    with TemporaryDirectory(prefix="gdm-graph-", dir=rootfs / "tmp") as scratch:
        scratch = Path(scratch)
        inside = "/" + str(scratch.relative_to(rootfs))
        with tarfile.open(fileobj=BytesIO(git(repo, "archive", revision, "src", "lib"))) as archive:
            for member in archive:
                if member.isfile() and (member.name.endswith(".h") or member.name in sources):
                    dest = scratch / member.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(archive.extractfile(member).read())
        for source in sources:
            directory, name = source.rsplit("/", 1)
            flags = ["gcc", "-std=gnu99", "-O1", "-g", "-DHAVE_CONFIG_H",
                     "-I" + inside + "/src", "-I" + inside + "/lib",
                     "-I" + str(template / "src"), "-I" + str(template / "lib"),
                     "-I" + str(template), "-I" + str(template / "lib" / "uniwidth"),
                     "-fdump-tree-ssa-lineno-blocks-vops", "-c", name, "-o", "unit.o"]
            cmd = ["unshare", "-Ur", "chroot", str(rootfs), "/bin/sh", "-c",
                   'cd "$1" && shift && exec "$@"', "compile", inside + "/" + directory, *flags]
            done = subprocess.run(cmd, capture_output=True, timeout=90)
            if done.returncode:
                raise RuntimeError(revision + "/" + source + ": " + done.stderr.decode(errors="replace")[-4500:])
            dump, = (scratch / directory).glob(name + ".*.ssa")
            graph.add_unit(source, (scratch / source).read_text(errors="replace"), dump.read_text(errors="replace"))
        return graph.finish({"language": "C", "revision": revision, "translation_units": sources,
                             "configured_build_revision": plan["build_revision"],
                             "extractor": "CoREBenchx GCC 4.8.4 initial GIMPLE SSA, -O1",
                             "scope": "All functions with statements in changed production C translation units",
                             "data_edges": "GCC scalar and conservative virtual-memory SSA def-use",
                             "control_edges": "Immediate postdominator frontier on GIMPLE CFG with virtual exit",
                             "call_edges": "Direct calls resolved to definitions in analyzed translation units"})


def run_one(job):
    plan, side, cache, rootfs, out = job
    result = make_dump_graph(plan, side, cache, rootfs)
    dest = out / plan["post"] / (side + ".json.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        with gzip.GzipFile(fileobj=tmp, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(result, separators=(",", ":")).encode())
    os.replace(tmp.name, dest)
    print(plan["case"], side, len(result["nodes"]), len(result["edges"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--rootfs", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--case", action="append", help="Optional CoREBench case ID")
    args = ap.parse_args()
    rootfs = (args.rootfs or args.cache / "corebench-env/rootfs").resolve()
    out = args.output or args.cache / "graph-50/graphs"
    plans = [json.loads(p.read_text()) for p in sorted(
        (args.cache / "portable-50/cases/coreutils-18").glob("*/plan.json"))]
    if not plans:
        raise RuntimeError("Missing Coreutils plans; run datasets/setup_50.py first")
    jobs = [(p, side, args.cache, rootfs, out) for p in plans for side in ("pre", "post")
            if not args.case or p["case"] in args.case]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = [pool.submit(run_one, job) for job in jobs]
        errors = []
        for job, future in zip(jobs, results):
            try:
                future.result()
            except Exception as error:
                errors.append(f'{job[0]["case"]}/{job[1]}: {error}')
        if errors:
            raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
