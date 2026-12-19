"""Rerun frozen schedules with native test runners, without returning labels to agents."""

import sys
import os
import time
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study
from group_baseline import JDK, references
from filtering import execute
from publish import score_filters

os.environ["JAVA_HOME"] = str(JDK)
os.environ["PATH"] = str(JDK / "bin") + ":" + os.environ["PATH"]
out = ROOT / ".local/src2"


def check(job):
    model, c = job
    path = out / model / c["post"]
    schedule = study.read(path / "schedule.json")["final"]
    plan, _, pre, post, _ = references(c)
    run = execute(plan, study.repo_for(c), {"agents": schedule})["agents"]
    counts = score_filters(pre, post, run)
    assert counts["scheduled"] == sum(map(len, schedule.values()))
    result = dict(
        counts=counts,
        seconds=run["wall_seconds"],
        errors=sum("error" in r for r in run["mutants"].values()),
    )
    (path / "verification.json").write_text(json.dumps(result))
    print(
        model,
        c["case"],
        counts["returned"],
        counts["scheduled"],
        result["errors"],
        flush=True,
    )


if __name__ == "__main__":
    pending = [(m, c) for m in ["sol", "qwen8"] for c in study.cases()]
    jobs = []
    deadline = time.time() + 1800
    with ProcessPoolExecutor(6) as pool:
        while pending and time.time() < deadline:
            for m, c in pending.copy():
                d = out / m / c["post"]
                if (d / "verification.json").exists():
                    pending.remove((m, c))
                elif (d / "schedule.json").exists():
                    jobs.append(pool.submit(check, (m, c)))
                    pending.remove((m, c))
            for job in jobs.copy():
                if job.done():
                    jobs.remove(job)
                    job.result()
            if pending:
                time.sleep(3)
        for job in jobs:
            job.result()
    if pending:
        raise SystemExit("Missing schedules")
