"""Unpack and inspect the downloaded CoREBench inventories."""

import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "dataset_construction" / "corebench"


def setup():
    counts = {}
    for repo, programs in (("corebench", ("findutils", "grep", "make")), ("corebenchx", ("coreutils",))):
        source = BENCHMARK / repo
        if not (source / "corebench" / "executeTests.sh").is_file():
            with tarfile.open(source / "corebench.tar.gz") as archive:
                archive.extractall(source, filter="data")
        for program in programs:
            tests = source / "corebench" / "subjects" / program / "tests"
            cases = [
                entry
                for entry in tests.iterdir()
                if entry.is_dir() and re.fullmatch(r"[0-9a-f]{8}_[0-9a-f]{8}", entry.name)
            ]
            if not cases:
                raise ValueError(f"Incomplete test inventory for {program}: {tests}")
            without_runner = [case.name for case in cases if not (case / "regression.sh").is_file()]
            counts[program] = {"cases": len(cases), "without_regression_sh": sorted(without_runner)}
    return counts


def check_seq():
    seq = shutil.which("seq")
    if not seq or not shutil.which("sh"):
        raise RuntimeError("The seq check requires a Linux shell and GNU seq")
    work = ROOT / "results" / "corebench-seq-check"
    version = work / "version"
    bin_dir = version / "src"
    bin_dir.mkdir(parents=True, exist_ok=True)
    executable = bin_dir / "seq"
    if not executable.exists():
        executable.symlink_to(seq)
    if executable.resolve() != Path(seq).resolve():
        raise RuntimeError(f"Unexpected executable at {executable}")
    script = (BENCHMARK / "corebenchx" / "corebench" / "subjects" / "coreutils"
              / "tests" / "3786fb6d_76f606a9" / "regression.sh")
    subprocess.run(["sh", str(script), str(version)], cwd=work, check=True)
    return {
        "case": "3786fb6d_76f606a9",
        "binary": subprocess.check_output([seq, "--version"], text=True).splitlines()[0],
        "result": "passed",
        "output": (work / "out").read_text(encoding="utf-8").strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-seq", action="store_true")
    args = parser.parse_args()
    result = {"regression_test_directories": setup()}
    if args.check_seq:
        result["current_seq_smoke_test"] = check_seq()
    report = ROOT / "results" / "corebench-setup.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(report.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
