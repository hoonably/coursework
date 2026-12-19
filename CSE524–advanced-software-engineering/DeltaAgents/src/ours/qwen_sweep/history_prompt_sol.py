"""Run fresh, independent ChatGPT-authenticated Sol low judgments on history packets."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from jsonschema import Draft202012Validator, ValidationError
from codex_blind import MODEL, audit
from run_sol_sweep import ENV, quota
from run_vllm_paired_rank import CACHE, digest, encode


DISABLED = ("memories", "apps", "plugins", "remote_plugin", "skill_search", "shell_tool",
            "unified_exec", "multi_agent", "goals", "hooks")
ISOLATION = ["--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
             "--sandbox", "read-only", "--enable", "skip_host_skill_discovery",
             *(item for feature in DISABLED for item in ("--disable", feature)),
             "-c", 'forced_login_method="chatgpt"', "-c", 'web_search="disabled"',
             "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_effort="low"',
             "-c", 'developer_instructions="Classify only the supplied source. No tools or memory."']
TRANSIENT = re.compile(r"temporar|try again|stream disconnect|timed? ?out|connection (?:reset|closed)|"
                       r"too many requests|\b(?:429|50[0234])\b|rate.?limit", re.I)
QUOTA = re.compile(r"usage.?limit|quota|usage cap|credit balance|insufficient credits", re.I)
WS_REFUSAL = (r"unexpected status 403 Forbidden: Unknown error, url: "
              r"wss://chatgpt\.com/backend-api/codex/responses, cf-ray: [0-9a-f]+-[A-Z]{3}")
WS_RETRY = re.compile(r"Reconnecting\.\.\. [1-5]/5 \(" + WS_REFUSAL + r"\)")
RATE_RETRY = re.compile(r"Reconnecting\.\.\. [1-5]/5 \(exceeded retry limit, last status: 429 Too Many Requests\)")
WS_FALLBACK = re.compile(r"Falling back from WebSockets to HTTPS transport\. " + WS_REFUSAL)


def read_jobs(source, runtime):
    jobs = {}
    schemas = {}
    with source.open() as stream:
        for line in stream:
            job = json.loads(line)
            key = job["key"]
            if not isinstance(key, str) or not key or key in jobs:
                raise ValueError(f"Invalid or duplicate key {key!r}")
            if not isinstance(job["prompt"], str):
                job["prompt"] = encode(job["prompt"])
            schema_text = encode(job["schema"])
            if schema_text not in schemas:
                Draft202012Validator.check_schema(job["schema"])
                schemas[schema_text] = Draft202012Validator(job["schema"])
            job["validator"] = schemas[schema_text]
            job["text"] = job["system"] + "\n" + job["prompt"]
            job["signature"] = digest(encode([runtime, job["system"], job["prompt"], job["schema"]]))
            jobs[key] = job
    return jobs


def error_messages(events):
    messages = []
    for event in events:
        if event.get("item", {}).get("type") == "error":
            messages.append(str(event["item"].get("message", "")))
        elif event["type"] in ("error", "turn.failed"):
            error = event.get("error", event)
            messages.append(str(error.get("message", "")) if isinstance(error, dict) else str(error))
    return messages


def make_receipt(job, events):
    # Codex reports this configuration advisory as an error item before turn.started.
    config = Path(ENV.get("CODEX_HOME", Path.home() / ".codex")) / "config.toml"
    advisory = ("Under-development features enabled: skip_host_skill_discovery. "
                "Under-development features are incomplete and may behave unpredictably. "
                "To suppress this warning, set `suppress_unstable_features_warning = true` in "
                f"{config}.")
    warnings = []
    audited = []
    turn_started = False
    for event in events:
        turn_started |= event["type"] == "turn.started"
        item = event.get("item", {})
        if (not turn_started and event["type"] == "item.completed" and item.get("type") == "error"
                and item.get("message") == advisory):
            warnings.append(advisory)
        elif (turn_started and event["type"] == "error" and RATE_RETRY.fullmatch(str(event.get("message", "")))):
            warnings.append("Codex service rate-limit retry")
        elif (turn_started and event["type"] == "error"
              and WS_RETRY.fullmatch(str(event.get("message", "")))):
            warnings.append("Codex WebSocket reconnect")
        elif (turn_started and event["type"] == "item.completed" and item.get("type") == "error"
              and WS_FALLBACK.fullmatch(str(item.get("message", "")))):
            warnings.append("Codex HTTPS transport fallback")
        else:
            audited.append(event)
    audit(audited)
    messages = [ev["item"]["text"] for ev in events if ev["type"] == "item.completed"
                and ev["item"]["type"] == "agent_message"]
    answer = json.loads(messages[-1])
    job["validator"].validate(answer)
    usage, = [ev["usage"] for ev in events if ev["type"] == "turn.completed"]
    for field in ("input_tokens", "output_tokens", "cached_input_tokens"):
        if type(usage.get(field)) is not int or usage[field] < 0:
            raise ValueError(f"Missing or invalid reported {field}")
    thread, = [ev["thread_id"] for ev in events if ev["type"] == "thread.started"]
    return dict(key=job["key"], signature=job["signature"], answer=answer, usage=usage,
                input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                cached_input_tokens=usage["cached_input_tokens"], thread_id=thread, cli_warnings=warnings,
                event_types=[ev.get("item", {}).get("type", ev["type"]) for ev in events])


def classify_job(job, runtime, staging, timeout):
    since = time.monotonic()
    started = time.time()
    attempts = []
    with tempfile.TemporaryDirectory(prefix="sol-history-") as scratch:
        work = Path(scratch) / "empty"
        work.mkdir()
        schema = Path(scratch) / "schema.json"
        schema.write_text(encode(job["schema"]))
        cmd = ["codex", "exec", *ISOLATION, "--cd", str(work), "-m", MODEL, "--json",
               "--output-schema", str(schema), "-"]
        for attempt in range(1, 4):
            tick = time.monotonic()
            events = []
            detail = ""
            try:
                proc = subprocess.run(cmd, cwd=work, env=ENV, input=job["text"], capture_output=True,
                                      text=True, timeout=timeout)
                events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
                if proc.returncode:
                    detail = f"Codex exit {proc.returncode}: " + " ".join(error_messages(events))
                else:
                    receipt = make_receipt(job, events)
                    attempts.append(dict(seconds=time.monotonic() - tick, status="success"))
                    elapsed = time.monotonic() - since
                    return dict(receipt, runtime=runtime, prompt_sha256=digest(job["text"]),
                                calls=attempt, attempts=attempts, seconds=elapsed, batch_seconds=elapsed,
                                batch_id=digest(encode([job["key"], job["signature"]])), batch_size=1,
                                batch_started_unix=started, batch_finished_unix=time.time())
            except subprocess.TimeoutExpired:
                detail = f"Request timed out after {timeout} seconds"
            except (KeyError, IndexError, ValueError, RuntimeError, ValidationError) as exc:
                detail = f"{type(exc).__name__}: {exc} " + " ".join(error_messages(events))
            attempts.append(dict(seconds=time.monotonic() - tick, status="error",
                                 usage=[e["usage"] for e in events if e["type"] == "turn.completed"]))
            # Keep failure diagnostics out of the report and the repository history.
            failure = staging / f"{digest(job['key'])}-{time.time_ns()}.json"
            failure.write_text(encode(dict(key=job["key"], attempt=attempt, error=detail[-2400:],
                                           seconds=attempts[-1]["seconds"], messages=error_messages(events),
                                           event_types=[ev["type"] for ev in events], usage=attempts[-1]["usage"])))
            if QUOTA.search(detail) or not TRANSIENT.search(detail) or attempt == 3:
                raise RuntimeError(f"{job['key']}: {detail[-450:]} (diagnostic {failure})")
            time.sleep(3 * attempt)


def completed(output, jobs):
    result = set()
    output.seek(0)
    while True:
        offset = output.tell()
        line = output.readline()
        if not line or not line.endswith(b"\n"):
            output.truncate(offset)
            break
        row = json.loads(line)
        key = row["key"]
        if key in result or key not in jobs or row["signature"] != jobs[key]["signature"]:
            raise ValueError(f"Duplicate or mismatched receipt {key}")
        jobs[key]["validator"].validate(row["answer"])
        result.add(key)
    return result


def run(source, target, workers, limit, floor, timeout):
    version = subprocess.check_output(["codex", "--version"], text=True, env=ENV).strip()
    runtime = dict(model=MODEL, reasoning_effort="low", codex=version, isolation=ISOLATION)
    jobs = read_jobs(source, runtime)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a+b") as output:
        fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completed(output, jobs)
        pending = [j for k, j in jobs.items() if k not in done][:limit]
        if not pending:
            return
        auth = subprocess.run(["codex", "login", "status"], env=ENV, capture_output=True,
                              text=True, check=True, timeout=30)
        if "logged in using chatgpt" not in (auth.stderr + auth.stdout).lower():
            raise RuntimeError("The worker requires an authenticated ChatGPT Codex session")
        staging = CACHE / "history-prompt-sol" / digest(str(target.resolve()))[:24]
        staging.mkdir(parents=True, exist_ok=True)
        errors = []
        sent = 0
        live = set()
        next_quota_check = 0
        with ThreadPoolExecutor(workers) as pool:
            while live or (sent < len(pending) and not errors):
                if floor > 0 and not errors and sent < len(pending) and sent >= next_quota_check:
                    try:
                        left = quota()
                        print(f"Subscription remaining {left:g}%", flush=True)
                        if left <= floor:
                            errors.append(f"Subscription remaining {left:g}% reached floor {floor:g}%")
                    except Exception as exc:
                        errors.append(f"Quota check: {exc}")
                    next_quota_check = sent + 24
                while not errors and len(live) < workers and sent < len(pending):
                    live.add(pool.submit(classify_job, pending[sent], runtime, staging, timeout))
                    sent += 1
                if not live:
                    break
                finished, live = wait(live, return_when=FIRST_COMPLETED)
                for future in finished:
                    try:
                        row = future.result()
                    except Exception as exc:
                        errors.append(str(exc))
                        continue
                    output.write((encode(row) + "\n").encode())
                    output.flush()
                    os.fsync(output.fileno())
                    done.add(row["key"])
                    print(f"{len(done)}/{len(jobs)} saved, {row['key']}, {row['seconds']:.1f}s", flush=True)
        if errors:
            raise RuntimeError(f"{len(done)}/{len(jobs)} saved. " + " | ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Maximum remaining requests for this invocation")
    parser.add_argument("--floor", type=int, default=0, help="Pause at this remaining usage percentage")
    parser.add_argument("--timeout", type=int, default=360)
    args = parser.parse_args()
    if (args.input.resolve() == args.output.resolve() or args.workers < 1 or args.timeout < 1
            or args.limit is not None and args.limit < 1 or not 0 <= args.floor <= 100):
        parser.error("Check input/output, worker count, request limit, usage floor, and timeout")
    run(args.input, args.output, args.workers, args.limit, args.floor, args.timeout)
