"""Re-run the frozen GPT-6.2 Sol (Low) direct-ranking experiment with your own Codex CLI login."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from fractions import Fraction
import fcntl
import gzip
import hashlib
import json
import os
import select
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
MODEL = "gpt-6.2-sol"
MERGES = ("tier_percentile", "percentile", "tier_percentile_distance")
ENV = {
    k: v for k, v in os.environ.items()
    if not k.startswith(("OPENAI_", "CODEX_API_", "AZURE_OPENAI_"))
    and k not in {"CODEX_THREAD_ID", "CODEX_INTERNAL_ORIGINATOR_OVERRIDE", "CODEX_SANDBOX"}
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def read(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    Path(handle.name).replace(path)


def remaining():
    requests = (
        {"id": 1, "method": "initialize", "params": {"clientInfo": {"name": "mutant_gdm", "version": "1"}}},
        {"method": "initialized"}, {"id": 2, "method": "account/rateLimits/read"},
    )
    with subprocess.Popen(["codex", "app-server"], env=ENV, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as process:
        try:
            process.stdin.write("".join(encode(x) + "\n" for x in requests))
            process.stdin.flush()
            while select.select([process.stdout], [], [], 20)[0]:
                line = process.stdout.readline()
                if not line:
                    break
                event = json.loads(line)
                if event.get("id") == 2:
                    result = event["result"]
                    if not result.get("ordinaryUsageAllowed", True):
                        return 0
                    return 100 - result["rateLimits"]["primary"]["usedPercent"]
        finally:
            if process.poll() is None:
                process.terminate()
    raise RuntimeError("Could not read the account's Codex allowance")


def request(job, prompt):
    packet = job["packet"]
    ids = sorted(packet["candidates"])
    if digest(packet) != job["sha256"]:
        raise ValueError("Frozen source packet failed checksum")
    element = dict(type="object", properties={"id": {"type": "string", "enum": ids},
                                               "tier": {"type": "integer", "enum": list(range(5))}},
                   required=["id", "tier"], additionalProperties=False)
    schema = dict(type="object", properties={"ranking": {"type": "array", "items": element}},
                  required=["ranking"], additionalProperties=False)
    text = prompt + "\n" + encode(packet)
    return text, schema, digest([MODEL, "low", text, schema])


def rerank(job, cache, prompt, floor):
    packet = job["packet"]
    ids = set(packet["candidates"])
    text, schema, signature = request(job, prompt)
    path = cache / (job["name"] + ".json")
    if path.exists():
        cached = read(path)
        if cached["signature"] != signature:
            raise ValueError(f"Cached prompt differs for {job['name']}")
        return
    for attempt in range(2):
        if remaining() <= floor:
            return
        payload = text
        if attempt:
            payload = prompt + f"\nBefore returning, check that all {len(ids)} IDs appear once.\n" + encode(packet)
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="mutant-gdm-blind-") as temp:
            directory = Path(temp)
            empty = directory / "empty"
            empty.mkdir()
            output_schema = directory / "schema.json"
            output_schema.write_text(encode(schema), encoding="utf-8")
            result = subprocess.run([
                "codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                "--skip-git-repo-check", "--sandbox", "read-only",
                "--disable", "memories", "--disable", "unified_exec", "--disable", "shell_tool",
                "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
                "-c", "project_doc_max_bytes=0", "-c",
                'developer_instructions="Classify only the supplied source. No tools or memory."',
                "--cd", str(empty), "-m", MODEL, "-c", 'model_reasoning_effort="low"',
                "--json", "--output-schema", str(output_schema), "-",
            ], cwd=empty, input=payload, env=ENV, text=True, capture_output=True, timeout=1000)
        if result.returncode:
            raise RuntimeError(f"Codex failed on {job['name']}: {result.stderr[-350:]}")
        events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        allowed = {"thread.started", "turn.started", "turn.completed",
                   "item.completed", "item.started", "item.updated"}
        if any(e["type"] not in allowed or ("item" in e and e["item"].get("type") not in
               {"agent_message", "reasoning", "plan"}) for e in events):
            raise RuntimeError("Unexpected tool or command in ranking session")
        completed = [e["usage"] for e in events if e["type"] == "turn.completed"]
        messages = [e["item"]["text"] for e in events if e["type"] == "item.completed"
                    and e["item"].get("type") == "agent_message"]
        if len(completed) != 1 or not messages:
            raise RuntimeError("Incomplete Codex session")
        answer = json.loads(messages[-1])["ranking"]
        aliases = [item["id"] for item in answer]
        if len(aliases) == len(ids) and set(aliases) == ids:
            save(path, dict(ranking=answer, usage=completed[0], seconds=time.monotonic()-start,
                            signature=signature, retry=bool(attempt)))
            print(job["name"], flush=True)
            return
    raise ValueError(f"Repeated candidate ID omission or duplication in {job['name']}")


def collect(jobs, cache, prompt, workers, floor):
    tasks = iter(job for job in jobs if not (cache / (job["name"] + ".json")).exists())
    active = set()
    stopped = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while active or not stopped:
            left = remaining()
            if left <= floor:
                stopped = True
            slots = 1 if left <= floor+1 else workers
            while not stopped and len(active) < slots:
                job = next(tasks, None)
                if job is None:
                    stopped = True
                    break
                active.add(pool.submit(rerank, job, cache, prompt, floor))
            if active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for task in done:
                    task.result()
    return sum((cache / (j["name"] + ".json")).exists() for j in jobs)


def score(jobs, cache, truth, merge, prompt):
    by_commit = {}
    usage = {"input_tokens": 0, "output_tokens": 0}
    for job in jobs:
        receipt = read(cache / (job["name"] + ".json"))
        ranking = receipt["ranking"]
        _, _, signature = request(job, prompt)
        ids = set(job["packet"]["candidates"])
        if (receipt["signature"] != signature or len(ranking) != len(ids)
                or {x["id"] for x in ranking} != ids):
            raise ValueError(f"Invalid local receipt for {job['name']}")
        candidates = by_commit.setdefault(job["commit"], {})
        for index, row in enumerate(ranking):
            candidates[row["id"]] = (-row["tier"], Fraction(2*index+1, 2*len(ranking)))
        for metric in usage:
            usage[metric] += receipt["usage"][metric]
    cases = []
    for commit, ranks in by_commit.items():
        items = truth[commit]["candidates"]
        if set(ranks) != set(items):
            raise ValueError("Candidate coverage differs from the frozen cohort")
        maximum = max(1, max(value[2] for value in items.values()))

        def key(alias):
            tier, position = ranks[alias]
            candidate_id, _, distance = items[alias]
            if merge == "percentile":
                return position, tier, candidate_id
            if merge == "tier_percentile_distance":
                position += Fraction(distance, 4*maximum)
            return tier, position, candidate_id

        order = sorted(ranks, key=key)
        relevant = [i for i,a in enumerate(order,1) if items[a][1] == 1]
        cases.append(dict(case=truth[commit]["case"], size=len(order), positive_ranks=relevant))
    positives = [r for case in cases for r in case["positive_ranks"]]
    hits = {str(k): sum(r <= k for r in positives) for k in (5,10,20,50)}
    return dict(cases=cases, hits=hits, positives=len(positives),
                recall={k: n/len(positives) if positives else None for k,n in hits.items()},
                usage=usage, merge=merge)


def selection_key(result):
    positive_ranks = [p for case in result["cases"] for p in case["positive_ranks"]]
    return (-result["hits"]["10"], -sum(any(p <= 10 for p in c["positive_ranks"]) for c in result["cases"]),
            -sum(1/p for p in positive_ranks), result["usage"]["input_tokens"], MERGES.index(result["merge"]))


def run_stage(inputs, stage, radii, args, merge=None):
    started = time.monotonic()
    answers = []
    ready = []
    coverage = {}
    for radius in radii:
        jobs = inputs["stages"][stage][str(radius)]
        prompt = inputs["prompts"][str(radius)]
        cache = args.output / "answers" / stage / str(radius)
        before = sum((cache / (j["name"] + ".json")).exists() for j in jobs)
        n = collect(jobs, cache, prompt, args.workers, args.floor) if before < len(jobs) else before
        coverage[radius] = {"completed": n, "expected": len(jobs), "new_responses": n-before}
        if n == len(jobs):
            ready.append((radius,jobs,cache))
    if ready:
        truth = read(HERE / f"scoring-{stage}.json.gz")
        for radius,jobs,cache in ready:
            prompt = inputs["prompts"][str(radius)]
            answers.extend(dict(radius=radius, **score(jobs,cache,truth,m,prompt))
                           for m in ((merge,) if merge else MERGES))
    report = dict(stage=stage, coverage=coverage, results=sorted(answers, key=selection_key),
                  wall_seconds=round(time.monotonic()-started,2), remaining=remaining())
    save(args.output / f"{stage}.json",report)
    print(encode(dict(stage=stage, coverage=coverage, remaining=report["remaining"])),flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("final", "sweep"), default="final")
    parser.add_argument("--radius", type=int, choices=(8,24,48), default=24)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--floor", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(".local/datasets/mutant-repro"))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or not 0 <= args.floor <= 99:
        parser.error("Workers must be positive and floor must be 0–99")
    inputs = read(HERE / "frozen-inputs.json.gz")
    if args.audit:
        for stage, variants in inputs["stages"].items():
            truth = read(HERE / f"scoring-{stage}.json.gz")
            for radius, jobs in variants.items():
                for job in jobs:
                    request(job, inputs["prompts"][radius])
                for commit, info in truth.items():
                    aliases = [a for j in jobs if j["commit"] == commit for a in j["packet"]["candidates"]]
                    if len(aliases) != len(info["candidates"]) or set(aliases) != set(info["candidates"]):
                        raise ValueError("Frozen population mismatch")
        print("Frozen packets and complete candidate populations verified without model calls.")
        return
    check = subprocess.run(["codex","login","status"], env=ENV, capture_output=True, text=True, check=True)
    if "logged in using chatgpt" not in (check.stdout + check.stderr).lower():
        raise SystemExit("Run codex login using your ChatGPT account.")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "final":
            run_stage(inputs,"holdout",(args.radius,),args,"tier_percentile_distance")
        else:
            dev = run_stage(inputs,"development",(8,24,48),args)
            if all(x["completed"] == x["expected"] for x in dev["coverage"].values()):
                winner = {k:dev["results"][0][k] for k in ("radius","merge")}
                save(args.output / "locked.json",winner)
                run_stage(inputs,"holdout",(winner["radius"],),args,winner["merge"])


if __name__ == "__main__":
    main()
