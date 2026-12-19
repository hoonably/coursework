"""Fresh reference using the report's exact file packets and the same API tier."""

from rounds import study, read, write, OUT, ask, execute
from concurrent.futures import ThreadPoolExecutor
import json
import time
import re
import math
from collections import defaultdict


def infer(job):
    key = job["key"]
    pattern = job["schema"]["properties"]["grades"]["pattern"]
    r = ask(
        OUT / "control",
        key,
        job["system"],
        job["prompt"],
        lambda a: re.fullmatch(pattern, a.get("grades", "")),
        job["schema"],
    )
    return key, r["grades"]


def build(c, info, replies):
    scores = defaultdict(dict)
    for k, (file, batch) in info["jobs"].items():
        scores[file].update(zip(batch, map(int, replies[k]), strict=True))
    n = math.ceil(len(info["tests"]) / 4)
    jobs = {
        m: study.ordered_tests(info["tests"], scores[file])[:n]
        for m, file in info["selected"].items()
    }
    plan = read(study.Path(c["path"]) / "plan.json")
    result = execute(plan, study.repo_for(c), {"file": jobs})["file"]
    write(OUT / c["case"] / "file.json", result)
    print(c["case"], round(result["wall_seconds"], 2), flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = list(map(json.loads, (study.WORK / "jobs.jsonl").read_text().splitlines()))
    cases = study.cases()
    data = read(study.WORK / "inputs.json")
    dest = OUT / "control"
    if list(dest.glob("*.json")):
        raise RuntimeError("Timing requires a fresh control folder")
    with ThreadPoolExecutor(8) as pool:
        t = time.monotonic()
        answers = dict(pool.map(infer, jobs))
        llm = time.monotonic() - t
        write(OUT / "control-clock.json", dict(infer=llm))
        print("LLM", llm, flush=True)
        t = time.monotonic()
        list(pool.map(lambda c: build(c, data[c["post"]], answers), cases))
        write(OUT / "control-clock.json", dict(infer=llm, cpu=time.monotonic() - t))


if __name__ == "__main__":
    main()
