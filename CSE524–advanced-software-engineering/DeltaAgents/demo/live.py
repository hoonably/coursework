"""Run the exact Cli-37 witness offline with Git and a locally installed JDK 17."""

import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter

if __package__:
    from .evidence import ROOT, cases
else:
    from evidence import ROOT, cases


RUNNER = ROOT / "src/history_selection"
BUNDLE = ROOT / "datasets/commons-cli-16/source.bundle"
JARS = ROOT / "datasets/commons-csv-16/benchmark/Csv/lib"
DEPENDENCIES = (
    JARS / "junit/junit/4.12/junit-4.12.jar",
    JARS / "org/hamcrest/hamcrest-core/1.3/hamcrest-core-1.3.jar",
)
TIMEOUT = 30


def _run(*command, cwd):
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, timeout=TIMEOUT, check=False,
    )
    if result.returncode:
        details = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"{Path(command[0]).name} exited {result.returncode}\n{details}")
    return result.stdout


def _export(repo, revision, source, destination):
    payload = _run("git", "-C", repo, "archive", revision, source, cwd=destination)
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        archive.extractall(destination, filter="data")


def _classpath(paths):
    return os.pathsep.join(map(str, paths))


def _compile(javac, source_files, destination, dependencies, work, *options):
    destination.mkdir()
    _run(
        javac, "-J-XX:ActiveProcessorCount=1", "-encoding", "UTF-8", "-proc:none",
        "-cp", _classpath(dependencies), "-d", destination,
        *options, *source_files, cwd=work,
    )


def _test(java, dependencies, work, test_file, test_class, test_id):
    output = _run(
        java, "--add-opens=java.base/java.lang=ALL-UNNAMED",
        "-Dgdm.projectPackage=org.apache.commons.cli.", "-Dgdm.junit3=true",
        f"-Dgdm.tests={test_file}", "-XX:ActiveProcessorCount=1", "-Xmx192m",
        "-Dfile.encoding=UTF-8", "-Duser.language=en", "-Duser.country=US",
        "-Duser.timezone=UTC", "-cp", _classpath(dependencies),
        "MethodSuite", test_class, cwd=work,
    ).decode(errors="replace")
    records = [
        line.split("\t") for line in output.splitlines() if line.startswith("GDM-OUT\t")
    ]
    if (
        len(records) != 1
        or len(records[0]) != 4
        or records[0][1] != test_id
        or records[0][2] not in {"PASS", "FAIL"}
    ):
        raise RuntimeError(f"Runner did not return a comparable outcome for {test_id}\n{output}")
    return records[0][2], output


def _java_tool(name, java_home):
    command = java_home / "bin" / name if java_home else name
    executable = shutil.which(command)
    if executable is None:
        raise RuntimeError(f"{name} was not found. Set JAVA_HOME to a local JDK 17.")
    return Path(executable).resolve()


def run_cli37(java_home=None, *, capture=None):
    """Compile both revisions, then run the original and archived mutation on each."""
    started = perf_counter()
    jvm_seconds = {}
    # Reuse the benchmark mutation writer, including the parent reach marker.
    sys.path.insert(0, str(RUNNER))
    try:
        from cohort import changed_source, digest
    finally:
        sys.path.pop(0)

    javac = _java_tool("javac", java_home)
    java = _java_tool("java", java_home)
    case = next(case for case in cases() if case["id"] == "commons-cli-37")
    mutation = case["mutation"]
    identity = "/".join(
        [case["child_commit"], mutation["file"], str(mutation["line"]),
         str(mutation["column"]), mutation["original"]]
    )
    if digest(identity.encode())[:16] != case["mutant_id"]:
        raise ValueError("Mutation metadata does not match the recorded mutant ID.")
    test_id = case["default_test"]
    test_class = test_id.split("#", 1)[0]
    archived = next(row["reference"] for row in case["tests"] if row["id"] == test_id)
    observed = {}

    with TemporaryDirectory(prefix="gdm-live-cli37-") as temp:
        work = Path(temp)
        repo = work / "subject.git"
        _run("git", "clone", "--quiet", "--bare", BUNDLE, repo, cwd=work)
        test_path = Path("src/test/java")
        _export(repo, case["parent_commit"], test_path, work)
        test_source = work / test_path / (test_class.replace(".", "/") + ".java")
        runner = RUNNER / "MethodSuite.java"
        if capture is not None:
            runner = capture.prepare(work, test_source, runner, case)
        test_classes = work / "test-classes"
        subset = work / "test-ids"
        subset.write_text(test_id + "\n", encoding="utf-8")

        for side, benchmark_side in (("parent", "pre"), ("child", "post")):
            tree = work / side
            tree.mkdir()
            _export(repo, case[f"{side}_commit"], "src/main/java", tree)
            source = tree / mutation["file"]
            original = source.read_bytes()
            if capture is not None:
                source.write_bytes(capture.instrument(side, original, mutant=False))
            classes = tree / "original-classes"
            source_files = sorted((tree / "src/main/java").rglob("*.java"))
            _compile(javac, source_files, classes, DEPENDENCIES, work)

            if side == "parent":
                _compile(
                    javac, [test_source, runner, RUNNER / "Trace.java"],
                    test_classes, [classes, *DEPENDENCIES], work,
                    "-sourcepath", work / test_path,
                )

            mutant = changed_source(original, mutation, benchmark_side)
            if capture is not None:
                mutant = capture.instrument(side, mutant, mutant=True)
            source.write_bytes(mutant)
            mutant_classes = tree / "mutant-classes"
            _compile(
                javac, [source], mutant_classes, [classes, test_classes, *DEPENDENCIES],
                work,
            )
            baseline = [classes, test_classes, *DEPENDENCIES]
            for variant, classpath in (("original", baseline), ("mutant", [mutant_classes, *baseline])):
                key = f"{side}_{variant}"
                run_started = perf_counter()
                observed[key], output = _test(java, classpath, work, subset, test_class, test_id)
                if capture is not None:
                    capture.observe(key, output)
                jvm_seconds[key] = perf_counter() - run_started

    elapsed = perf_counter() - started
    return {
        "case": case["id"],
        "mutant": case["mutant_id"],
        "test": test_id,
        "observed": observed,
        "timing": {
            "wall_seconds": elapsed,
            "jvm_seconds": jvm_seconds,
            "other_seconds": elapsed - sum(jvm_seconds.values()),
        },
        "archived": archived,
        "matches_reference": observed == archived,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--java-home", type=Path, default=os.environ.get("JAVA_HOME"))
    parser.add_argument("--json", action="store_true", help="Print the result as JSON")
    args = parser.parse_args()
    try:
        result = run_cli37(args.java_home)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Live Cli-37 run failed. {error}\n")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f'{result["case"]} · {result["mutant"]} · {result["test"]}')
        for field, outcome in result["observed"].items():
            print(f'  {field.replace("_", " "):<16} {outcome:<4}  (archived {result["archived"][field]})')
        print(f"Fresh run: {result['timing']['wall_seconds']:.2f} s elapsed; "
              f"{sum(result['timing']['jvm_seconds'].values()):.2f} s in four JVM invocations.")
        print("Matches archived outcomes." if result["matches_reference"] else "Differs from archived outcomes.")
    return 0 if result["matches_reference"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
