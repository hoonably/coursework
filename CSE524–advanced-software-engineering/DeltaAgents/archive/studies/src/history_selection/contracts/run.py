"""Build paired source mutants and run the frozen functional contracts."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from acquire import lock
from cli_cases import limits
from cohort import CACHE, cohort, load, repository, save
from core_suite import CoreSuite

BASELINE = HERE.parent / "results/full-cohort"
PROJECT = "coreutils-18"
WORK = CACHE / "functional-contracts"
CASES = load(HERE / "cases.json")
FIXTURE = {"a": "alpha\nquartz\n", "b": "red\n", "sub/inside": "p\n"}
GROUP_FILES = ("plan", "static", "model", "online", "evaluation")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def campaign_inputs():
    archive = BASELINE / "observations.tar.gz"
    signature = load(BASELINE / "provenance.json")["evidence_sha256"]
    if sha(archive) != signature:
        raise ValueError("Original campaign archive hash mismatch")
    groups = {}
    with tarfile.open(archive) as stream:
        for item in stream:
            parts = Path(item.name).parts
            if len(parts) == 3 and parts[0] == PROJECT and Path(parts[2]).stem in GROUP_FILES:
                groups.setdefault(parts[1], {})[Path(parts[2]).stem] = json.load(stream.extractfile(item))
    expected = {case["post"][:12] for case in cohort(PROJECT)}
    if set(groups) != expected or len(expected) != 18:
        raise ValueError("Registered commit inventory mismatch")
    if sum(len(g["plan"]["candidates"]) for g in groups.values()) != 2765:
        raise ValueError("Registered candidate inventory mismatch")
    inputs = {p.name: sha(p) for p in (HERE/"run.py", HERE/"cases.json", HERE/"README.md",
                                        HERE.parent/"core_suite.py", HERE.parent/"cli_cases.py")}
    inputs["baseline"] = signature
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return groups, inputs, WORK / identity


def path_state(base, test):
    observed = {}
    for name in sorted(set(test.get("files", {})) | set(test.get("modes", {})) | set(test.get("directories", []))):
        path = base/name
        try:
            mode = path.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            observed[name] = {"type": "absent"}
            continue
        kind = "file" if stat.S_ISREG(mode) else "directory" if stat.S_ISDIR(mode) else "other"
        state = {"type": kind}
        if name in test.get("modes", {}):
            state["mode"] = format(stat.S_IMODE(mode), "04o")
        if kind == "file" and name in test.get("files", {}):
            state["content"] = path.read_bytes().hex()
        observed[name] = state
    return observed


def matches(test, code, stdout, files):
    if code != test.get("exit", 0):
        return False
    if "stdout" in test and stdout != test["stdout"].encode():
        return False
    if "tokens" in test and stdout.split() != [s.encode() for s in test["tokens"]]:
        return False
    for name, expected in test.get("files", {}).items():
        expected_state = "absent" if expected is None else "file"
        if files[name]["type"] != expected_state or (expected is not None and files[name]["content"] != expected.encode().hex()):
            return False
    return (all(files[name]["type"] == "directory" for name in test.get("directories", []))
            and all(files[name].get("mode") == mode for name, mode in test.get("modes", {}).items()))


def invoke(program, binary, test):
    with TemporaryDirectory() as tmp, TemporaryFile() as out:
        base = Path(tmp)
        (base / "sub").mkdir()
        for name, content in FIXTURE.items():
            (base / name).write_bytes(content.encode())
        try:
            run = subprocess.run([program, *test["argv"]], executable=binary, cwd=base,
                                 input=test.get("stdin", "").encode(), stdout=out, stderr=subprocess.DEVNULL,
                                 timeout=1, umask=0o022, preexec_fn=limits,
                                 env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TZ": "UTC"})
        except subprocess.TimeoutExpired:
            return {"unknown": "timeout"}
        if run.returncode < 0:
            return {"unknown": f"signal {-run.returncode}"}
        out.seek(0)
        stdout = out.read()
        try:
            files = path_state(base, test)
        except PermissionError:
            return {"unknown": "observer permission denied"}
        # Keep a sample for inspection and a digest of the full checked observation.
        payload = [run.returncode, stdout.hex() if "stdout" in test or "tokens" in test else None, files]
        return {"exit": run.returncode, "weak": run.returncode == test.get("exit", 0),
                "strong": matches(test, run.returncode, stdout, files),
                "stdout": stdout[:80].hex(), "files": files,
                "digest": hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()}


def observe(binaries):
    return {program+"/"+test["name"]: invoke(program, binary, test)
            for program, binary in binaries.items() for test in CASES[program]}


def measure(plan, side, repo, out):
    started = monotonic()
    with TemporaryDirectory() as tmp:
        runner = CoreSuite(plan, repo, side, Path(tmp))
        try:
            original = observe(runner.binaries)
            setup_seconds = monotonic() - started
            records = {}
            for row in plan["candidates"]:
                path = runner.tree / row["file"]
                code = runner.sources[row["file"]]
                offset = row["before_byte" if side == "pre" else "after_byte"]
                old = row["original"].encode()
                if code[offset:offset+len(old)] != old:
                    raise ValueError("Unmatched mutation site: "+row["id"])
                path.write_bytes(code[:offset] + row["replacement"].encode() + code[offset+len(old):])
                start_build = monotonic()
                try:
                    runner.build()
                except (RuntimeError, subprocess.TimeoutExpired) as err:
                    records[row["id"]] = {"build_error": str(err)[-1200:], "build_seconds": monotonic()-start_build}
                else:
                    start_tests = monotonic()
                    outcomes = observe(runner.binaries)
                    records[row["id"]] = {"tests": outcomes, "build_seconds": start_tests-start_build,
                                          "test_seconds": monotonic()-start_tests}
                finally:
                    path.write_bytes(code)
        finally:
            runner.close()
    result = {"revision": plan[side], "side": side, "case": plan["case"], "original": original,
              "mutants": records, "setup_seconds": setup_seconds, "seconds": monotonic()-started}
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".tmp")
    with gzip.open(temporary, "wt", compresslevel=5) as file:
        json.dump(result, file, separators=(",", ":"))
    temporary.replace(out)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=24)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    groups, inputs, work = campaign_inputs()
    repo = repository(PROJECT)
    with lock(work/"campaign.lock"):
        started, before = stamp(), monotonic()
        jobs = {}
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for key, group in sorted(groups.items(), key=lambda pair: -pair[1]["plan"]["eligible"]):
                for repeat in ("first", "second"):
                    for side in ("pre", "post"):
                        file = work/key/repeat/(side+".json.gz")
                        if not file.exists():
                            future = pool.submit(measure, group["plan"], side, repo, file)
                            jobs[future] = str(file.relative_to(work))
            failures = {}
            for future in as_completed(jobs):
                try:
                    future.result()
                except Exception as exc:
                    failures[jobs[future]] = repr(exc)
                print(stamp(), jobs[future], failures.get(jobs[future], "ok"), flush=True)
        if jobs:
            save(work/"attempts"/(started.replace(":", "-")+".json"), {
                "started": started, "ended": stamp(), "seconds": monotonic()-before, "workers": args.jobs,
                "scheduled": len(jobs), "failures": failures, "inputs": inputs})
        if failures:
            raise RuntimeError(f"{len(failures)} unfinished jobs")
        print(work)


if __name__ == "__main__":
    main()
