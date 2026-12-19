import fcntl
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from cohort import CACHE, HERE, digest, load, save
from core_suite import CoreSuite
from java_suite import JavaSuite

WORK = CACHE / "history-selection"

def version(*names):
    return digest(b"".join((HERE/name).read_bytes() for name in names))


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def case_dir(case):
    return WORK / case["project"] / case["post"][:12]


def envelope(plan, phase):
    fingerprint = digest(json.dumps(plan, sort_keys=True).encode())
    if phase in ("pre","post"):
        files = ("cli_cases.py","core_suite.py") if plan["language"]=="C" else ("java_suite.py","MethodSuite.java","Trace.java")
        code = version("cohort.py","structure.py","acquire.py",*files)
    else:
        code = version("selection.py","campaign.py")
    return {"plan":fingerprint, "code":code, "phase":phase}


def matches(actual, expected):
    if actual == expected:
        return True
    if actual.get("plan") != expected["plan"] or actual.get("phase") != expected["phase"]:
        return False
    versions = load(HERE/"compatible-observers.json")
    return actual.get("code") in versions.get(expected["code"], [])


def read_stage(folder, plan, phase):
    path = folder / (phase+".json")
    data = load(path)
    if not matches(data["identity"], envelope(plan,phase)):
        raise ValueError(f"Stale {phase}. Rerun that stage for {folder}")
    return data


def collect(plan, repo, side, folder, retry):
    identity = envelope(plan,side)
    path = folder/(side+".json")
    partial = folder/(side+".partial.json")
    if path.exists() and matches(load(path)["identity"],identity) and not retry:
        return
    runner_cls = CoreSuite if plan["language"]=="C" else JavaSuite
    with TemporaryDirectory() as tmp:
        started = monotonic()
        runner = runner_cls(plan,repo,side,Path(tmp))
        try:
            outcomes = [runner.observe() for _ in range(2)]
            if not outcomes[0] or outcomes[0].keys()!=outcomes[1].keys():
                raise ValueError("Could not establish a repeatable original test inventory")
            reference = {t:v if v==outcomes[1][t] else None for t,v in outcomes[0].items()}
            if plan["language"]=="Java" and side=="pre":
                reference = {t:v if v=="PASS" else None for t,v in reference.items()}
            if not any(v is not None for v in reference.values()):
                raise ValueError("All original tests failed to provide a usable observation")
            env = {"backend":runner_cls.__name__}
            if plan["language"]=="Java":
                env["jdk"] = subprocess.check_output([runner.javac,"-version"],stderr=subprocess.STDOUT).decode().strip()
            else:
                env["image"] = "mboehme/corebenchx@sha256:8dc9098b99320ffdb7aa1ee55c354874c2ee71d35091256527bc35da348663f7"
            data = {"identity":identity,"environment":env,"original":reference,"mutants":{},
                    "excluded_classes":getattr(runner,"exclusions",{}),"setup_seconds":monotonic()-started, "original_runs":2}
            previous = partial if partial.exists() else path
            if previous.exists():
                old = load(previous)
                if matches(old["identity"],identity) and all(old.get(k)==data[k] for k in ("environment","original","excluded_classes")):
                    data["mutants"] = old["mutants"]
            for row in plan["candidates"]:
                key = row["id"]
                if key in data["mutants"] and not (retry and "error" in data["mutants"][key]):
                    continue
                t = monotonic()
                try:
                    measurements = runner.observe(row)
                    if measurements.keys() - reference.keys():
                        raise ValueError("A mutant introduced an unexpected test ID")
                    record = {"outcomes":measurements, "reached":runner.reached if side=="pre" else [],
                              "build_seconds":runner.build_seconds, "test_seconds":runner.test_seconds}
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError) as exc:
                    detail = getattr(exc,"stderr",None)
                    record = {"outcomes":{}, "error":detail.decode(errors="replace")[-1800:] if detail else str(exc)}
                data["mutants"][key] = {**record, "seconds":monotonic()-t}
                save(partial,data)
            save(path,data)
            partial.unlink(missing_ok=True)
        finally:
            if isinstance(runner,CoreSuite):
                runner.close()
