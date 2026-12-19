"""Rebuild relevance labels and kill lists by running paired historical mutants."""

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import signal
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ..evaluation.mudelta import read_rows

OURS = Path(__file__).resolve().parents[1]
COREBENCH = OURS / "dataset_construction" / "corebench"
DEFAULT_REPO = COREBENCH / "coreutils-source"
OUTPUT_LIMIT = 1024 * 1024
ADDRESS_LIMIT = 512 * 1024 * 1024


def local(path):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(OURS):
        raise ValueError(f"Path must be inside ours: {resolved}")
    return resolved


def read_json(path):
    return json.loads(local(path).read_text(encoding="utf-8"))


def write_json(path, item):
    path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")


def commit_info(repo, ref):
    return subprocess.check_output(
        ["git", "-C", repo, "show", "-s", "--format=%H %P %ct", ref],
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}, text=True,
    ).strip().split()


def behavior(command, test, directory, timeout):
    # Drain output to bounded files. A timeout or output-limit hit is an unknown observation.
    import resource

    def limits():
        resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT, OUTPUT_LIMIT))
        resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_LIMIT, ADDRESS_LIMIT))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    argv = [*command, *test["argv"]]
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TZ": "UTC",
           "TMPDIR": str(directory), "HOME": str(directory)}
    for key, value in test.get("environment", {}).items():
        if key not in ("TERM", "LS_COLORS") or not isinstance(value, str):
            raise ValueError("Unsupported case environment override")
        env[key] = value
    zero_prefix = test.get("stdin_zero_prefix", 0)
    payload = bytes.fromhex(test.get("stdin_hex", ""))
    if type(zero_prefix) is not int or not 0 <= zero_prefix <= OUTPUT_LIMIT - len(payload):
        raise ValueError("Case input exceeds the input limit")
    payload = b"\x00" * zero_prefix + payload
    with TemporaryDirectory(dir=directory) as work:
        work = Path(work)
        for entry in test.get("dangling_symlinks", []):
            relative = Path(entry)
            if relative.is_absolute() or not relative.parts or ".." in relative.parts:
                raise ValueError(f"Invalid case fixture path: {relative}")
            link = work / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to("nonexistent-corebench-target")
        for name in test.get("empty_files", []):
            if Path(name).name != name or name in ("", ".", "..", "stdout", "stderr"):
                raise ValueError(f"Invalid empty fixture filename: {name}")
            (work / name).touch(exist_ok=False)
        with (work / "stdout").open("w+b") as stdout, (work / "stderr").open("w+b") as stderr:
            with subprocess.Popen(
                argv, cwd=work, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                env=env, start_new_session=True, preexec_fn=limits,
            ) as process:
                try:
                    process.communicate(payload, timeout=timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    return None
                if (process.returncode == -signal.SIGXFSZ or stdout.tell() >= OUTPUT_LIMIT
                        or stderr.tell() >= OUTPUT_LIMIT):
                    return None
                executable = command[1] if Path(command[0]).name == "select_mutant.sh" else command[0]
                stderr.seek(0)
                diagnostics = stderr.read().replace(
                    os.fsencode(executable), os.fsencode(Path(executable).name)
                )
                return {"exit": process.returncode,
                        "stdout_sha256": digest(stdout),
                        "stderr_sha256": hashlib.sha256(diagnostics).hexdigest()}


def digest(file):
    file.seek(0)
    return hashlib.file_digest(file, "sha256").hexdigest()


def command(value):
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise ValueError("Expected a command as a list of arguments")
    executable = local(value[0])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"Executable is missing: {executable}")
    return [str(executable), *value[1:]]


def changed_source(repo, parent, revision, path):
    if not re.fullmatch(r"src/(seq|ls|od|cut|du)\.c", path):
        raise ValueError(f"Unexpected pilot source path: {path}")
    def source(rev):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{rev}:{path}"],
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}, encoding="utf-8",
        ).splitlines()

    before, after = source(parent), source(revision)
    changes = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    changed, removed, added = set(), 0, 0
    for operation, i, j, k, end in changes.get_opcodes():
        if operation != "equal":
            changed.update(range(k + 1, end + 1))
            if end == k and k < len(after):
                changed.add(k + 1)
            removed += j - i
            added += end - k
    return changed, {
        "NumHunks": sum(1 for _ in changes.get_grouped_opcodes()),
        "CommitAddedLines": added, "CommitRemovedLines": removed,
    }


def label_case(case, repo, directory, size, rng, timeout):
    case_id = case["case"]
    if not re.fullmatch(r"[0-9a-f]{8}_[0-9a-f]{8}", case_id):
        raise ValueError(f"Expected a CoREBench case ID: {case_id}")
    script = (COREBENCH / "corebenchx" / "corebench" / "subjects" / "coreutils" / "tests"
              / case_id / "regression.sh")
    if not script.is_file():
        raise ValueError(f"CoREBench regression script is missing for {case_id}")
    intro, fix = case_id.split("_")
    sha, parent, timestamp = commit_info(repo, intro)
    fixed_sha = commit_info(repo, fix)[0]
    for field, expected in (("pre_revision", parent), ("post_revision", sha), ("fixed_revision", fixed_sha)):
        if case[field] != expected:
            raise ValueError(f"{case_id}: {field} does not identify the expected historical revision")

    tests = read_json(case["tests"])
    ids = [test["id"] for test in tests]
    if not tests or len(ids) != len(set(ids)):
        raise ValueError(f"{case_id}: expected unique test IDs")
    if any(not isinstance(test["id"], str) or not isinstance(test["argv"], list)
           or not all(isinstance(arg, str) for arg in test["argv"]) for test in tests):
        raise ValueError(f"{case_id}: tests require a string ID and a list of arguments")
    originals = {
        role: {test["id"]: behavior(command(case[f"{role}_command"]), test, directory, timeout) for test in tests}
        for role in ("pre", "post", "fixed")
    }
    if any(observed is None for results in originals.values() for observed in results.values()):
        raise ValueError(f"{case_id}: an original execution timed out or exceeded output limits")
    for role in ("pre", "post"):
        meta = case.get(f"{role}_meta_command")
        if meta:
            executable = command(meta)
            if any(behavior(executable, test, directory, timeout) != originals[role][test["id"]]
                   for test in tests):
                raise ValueError(f"{case_id}: {role} MART mutant 0 disagrees with the original")
    fault_tests = []
    for test in tests:
        if not test.get("regression"):
            continue
        keys = test.get("regression_observations", ("exit", "stdout_sha256", "stderr_sha256"))
        if not keys or not set(keys) <= {"exit", "stdout_sha256", "stderr_sha256"}:
            raise ValueError("Unsupported CoREBench regression observation")
        observed = {role: tuple(results[test["id"]][key] for key in keys)
                    for role, results in originals.items()}
        if observed["pre"] == observed["fixed"] and observed["post"] != observed["fixed"]:
            fault_tests.append(test["id"])
    if not fault_tests:
        raise ValueError(f"{case_id}: the test manifest did not reproduce the CoREBench regression")

    pairs = list(read_rows(local(case["paired_mutants"])))
    seen_post, seen_pre = set(), set()
    for pair in pairs:
        if pair["id"] in seen_post or pair["pre_id"] in seen_pre:
            raise ValueError(f"{case_id}: expected a one-to-one pre/post mutant match")
        seen_post.add(pair["id"])
        seen_pre.add(pair["pre_id"])
    rng.shuffle(pairs)
    output, sites = [], []
    source_features = {}
    skipped = 0
    for pair in pairs:
        if len(output) >= size:
            break
        binaries = {role: command(pair[f"{role}_command"]) for role in ("pre", "post")}
        kills, witnesses = [], []
        for test in tests:
            key = test["id"]
            after = behavior(binaries["post"], test, directory, timeout)
            if after is None:
                break
            if after != originals["post"][key]:
                kills.append(key)
                before = behavior(binaries["pre"], test, directory, timeout)
                if before is None:
                    break
                if after != before:
                    witnesses.append(key)
        else:
            if type(pair["in_changed_component"]) is not bool:
                raise ValueError(f"{case_id}/{pair['id']}: changed-component flag must be Boolean")
            site = pair["site"]
            path = site["path"]
            if path not in source_features:
                source_features[path] = changed_source(repo, parent, sha, path)
            changed, commit_features = source_features[path]
            distance = min((abs(site["line"] - line) for line in changed), default=None)
            output.append({"id": pair["id"], "in_changed_component": pair["in_changed_component"],
                           "relevant": bool(witnesses), "kills": kills,
                           "features": {**pair["features"], **commit_features,
                                        "SourceLineDistanceToChange": distance},
                           "relevance_evidence": witnesses})
            sites.append({"id": pair["id"], **site})
            continue
        skipped += 1
    if len(output) < size:
        raise ValueError(f"{case_id}: only {len(output)} usable matched mutants, expected {size}")
    commit = {"id": intro, "revision": sha, "timestamp": int(timestamp),
              "case": case_id, "fault_revealing_tests": fault_tests}
    audit = {"pre_revision": parent, "post_revision": sha, "fixed_revision": fixed_sha,
             "test_outcomes": originals, "mapped_candidates": len(pairs),
             "skipped_inconclusive": skipped, "mutants": len(output),
             "relevant": sum(row["relevant"] for row in output)}
    return commit, output, sites, audit


def build(plans, output, repo, size, seed, timeout):
    cases = [case for plan in plans for case in read_json(plan)]
    if not cases:
        raise ValueError("The construction plan needs at least one CoREBench case")
    if len({case["case"].split("_")[0] for case in cases}) != len(cases):
        raise ValueError("Use distinct CoREBench fault-introducing commits")
    target = local(output)
    if target.exists():
        raise ValueError(f"Choose a new output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    commits, audit = [], {}
    rng = random.Random(seed)
    with TemporaryDirectory(dir=target.parent) as tmp:
        scratch = Path(tmp)
        staged = scratch / "output"
        staged.mkdir()
        for name in ("dataset", "sites"):
            (staged / name).mkdir()
        for case in cases:
            print(case["case"], flush=True)
            commit, rows, sites, details = label_case(case, local(repo), scratch, size, rng, timeout)
            commits.append(commit)
            audit[commit["id"]] = details
            for folder, records in (("dataset", rows), ("sites", sites)):
                file = staged / folder / f"{commit['id']}.jsonl"
                with file.open("w", encoding="utf-8") as stream:
                    for record in records:
                        stream.write(json.dumps(record) + "\n")
        write_json(staged / "dataset" / "commits.json", commits)
        write_json(staged / "provenance.json", {"seed": seed, "target_per_commit": size, "cases": audit})
        staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, action="append", required=True,
                        help="Case descriptor JSON; repeat for multiple cases")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--mutants-per-commit", type=int, default=49)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--timeout", type=float, default=3)
    args = parser.parse_args()
    try:
        if os.name != "posix" or args.mutants_per_commit < 1 or not 0 < args.timeout <= 60:
            raise ValueError("Run in WSL with a positive sample size and timeout up to 60 seconds")
        build(args.plan, args.output, args.repo, args.mutants_per_commit, args.seed, args.timeout)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
