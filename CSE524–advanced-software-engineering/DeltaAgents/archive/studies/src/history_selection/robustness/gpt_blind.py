"""Run the frozen blind mutant-selection pilot through the Responses API."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from getpass import getpass
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

KEY_FILE = Path.home() / ".config/openai/api-key"


def setup_key():
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise SystemExit("Run --setup-key in your own interactive server terminal.")
    if KEY_FILE.exists():
        raise SystemExit(f"A key is already saved at {KEY_FILE}.")
    key = getpass("OpenAI API key (input hidden): ").strip()
    if not key.startswith("sk-") or not key.isascii() or any(c.isspace() for c in key):
        raise SystemExit("Expected a single OpenAI secret key starting with sk-.")
    KEY_FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=KEY_FILE.parent) as temporary:
        temporary.write(key + "\n")
        temporary.flush()
        # The destination becomes visible only once complete, with the temp file's 0600 permissions.
        os.link(temporary.name, KEY_FILE)
    print(f"Saved to {KEY_FILE} with owner-only permissions.")


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/model-comparison"
PACKET = RESULTS / "blind-pilot.zip"
MODEL = "gpt-6.2-sol"
EFFORT = "medium"
MAX_OUTPUT_TOKENS = 8192
ENDPOINT = "https://api.openai.com/v1/responses"


def read_key():
    if key := os.environ.get("OPENAI_API_KEY"):
        return key
    if not KEY_FILE.is_file():
        raise SystemExit("API key unavailable. Run --setup-key in your own server terminal.")
    if KEY_FILE.stat().st_mode & 0o077:
        raise SystemExit(f"Set owner-only permissions on {KEY_FILE} (chmod 600).")
    return KEY_FILE.read_text().strip()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temporary:
        json.dump(data, temporary, ensure_ascii=False, indent=2)
        temporary.write("\n")
    Path(temporary.name).replace(path)


def payload_for(task_id, packet):
    task = packet["tasks"][task_id]
    n = task["choose"]
    choices = sorted(task["candidates"])
    return {
        "model": MODEL,
        "reasoning": {"effort": EFFORT},
        "service_tier": "default",
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "store": False,
        "instructions": packet["instructions"],
        "input": json.dumps({"tasks": packet["tasks"]}, ensure_ascii=False, separators=(",", ":")),
        "text": {"format": {
            "type": "json_schema",
            "name": "mutant_selection",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {task_id: {
                    "type": "array",
                    "items": {"type": "string", "enum": choices},
                    "minItems": n,
                    "maxItems": n,
                }},
                "required": [task_id],
                "additionalProperties": False,
            },
        }},
    }


def valid_selection(task_id, packet, answer):
    if not isinstance(answer, dict) or answer.keys() != {task_id}:
        raise ValueError("Unexpected task ID in model output")
    chosen = answer[task_id]
    task = packet["tasks"][task_id]
    if (not isinstance(chosen, list) or len(chosen) != task["choose"]
            or any(not isinstance(item, str) for item in chosen)
            or len(set(chosen)) != len(chosen) or not set(chosen).issubset(task["candidates"])):
        raise ValueError("Invalid selection size or IDs in model output")
    return chosen


def send_request(key, data):
    request = Request(ENDPOINT, data=data, headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
    }, method="POST")
    for attempt in range(3):
        try:
            with urlopen(request, timeout=240) as response:
                return json.load(response), response.headers.get("x-request-id"), attempt + 1
        except HTTPError as error:
            try:
                raw_code = json.load(error).get("error", {}).get("code")
            except (ValueError, AttributeError):
                raw_code = None
            code = raw_code if isinstance(raw_code, str) and raw_code.replace("_", "").isalnum() else "unknown"
            if (error.code not in {429, 500, 502, 503, 504}
                    or code in {"insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached"}
                    or attempt == 2):
                raise RuntimeError(f"Responses API HTTP {error.code} ({code})") from None
            delay = error.headers.get("Retry-After", "")
            sleep(min(30, float(delay)) if delay.isdecimal() else 2 ** (attempt + 1))
        except (URLError, TimeoutError):
            # Submission is ambiguous after an interrupted connection. Retain previous task receipts.
            raise RuntimeError("Responses API connection failed or timed out") from None


def run_task(task_id, packet, output, key):
    data = json.dumps(payload_for(task_id, packet), ensure_ascii=False, separators=(",", ":")).encode()
    request_hash = hashlib.sha256(data).hexdigest()
    path = output / "responses" / (task_id + ".json")
    if path.is_file():
        receipt = json.loads(path.read_text())
        if receipt["input_sha256"] != request_hash:
            raise ValueError(f"Existing response for {task_id} used a different prompt or model")
        valid_selection(task_id, packet, {task_id: receipt["selected"]})
        return receipt

    started = monotonic()
    result, request_id, attempts = send_request(key, data)
    if result.get("status") != "completed":
        reason = (result.get("incomplete_details") or {}).get("reason")
        reason = reason if reason in {"max_output_tokens", "content_filter"} else "unknown"
        raise RuntimeError(f"Response did not complete ({reason})")
    message = "".join(part["text"] for item in result["output"] if item["type"] == "message"
                      for part in item["content"] if part["type"] == "output_text")
    selected = valid_selection(task_id, packet, json.loads(message))
    receipt = {"model": result["model"], "response_id": result["id"], "request_id": request_id,
               "selected": selected, "usage": result["usage"], "seconds": monotonic() - started,
               "attempts": attempts, "input_sha256": request_hash}
    save_json(path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup-key", action="store_true", help="Store the key from a hidden terminal prompt")
    parser.add_argument("--output", type=Path, default=RESULTS / (MODEL + "-blind"))
    args = parser.parse_args()
    if args.setup_key:
        setup_key()
        return

    key = read_key()
    with ZipFile(PACKET) as archive:
        tasks = {Path(name).stem: json.loads(archive.read(name)) for name in sorted(archive.namelist())}
    if (len(tasks) != 18 or sum(t["tasks"][i]["choose"] for i, t in tasks.items()) != 168
            or sum(len(t["tasks"][i]["candidates"]) for i, t in tasks.items()) != 296
            or any(t["tasks"].keys() != {i} for i, t in tasks.items())):
        raise ValueError("Unexpected blind packet inventory")

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = monotonic()
        results = {}
        # Use one scored task to first verify the key, project and model access.
        first, *rest = tasks
        results[first] = run_task(first, tasks[first], args.output, key)
        print(f"1/{len(tasks)} tasks saved", flush=True)
        failures = []
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {pool.submit(run_task, i, tasks[i], args.output, key): i for i in rest}
            for future in as_completed(pending):
                i = pending[future]
                try:
                    results[i] = future.result()
                except (RuntimeError, ValueError) as exc:
                    failures.append(f"{i}: {exc}")
                else:
                    print(f"{len(results)}/{len(tasks)} tasks saved", flush=True)
        if failures:
            raise SystemExit("\n".join(failures))
        save_json(args.output / "answers.json", {i: results[i]["selected"] for i in sorted(results)})
        save_json(args.output / "run.json", {
            "packet_sha256": hashlib.sha256(PACKET.read_bytes()).hexdigest(),
            "model_requested": MODEL, "models_returned": sorted({r["model"] for r in results.values()}),
            "reasoning_effort": EFFORT, "tasks": len(results), "seconds": monotonic() - started,
            "input_tokens": sum(r["usage"]["input_tokens"] for r in results.values()),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in results.values()),
            "cached_input_tokens": sum((r["usage"].get("input_tokens_details") or {}).get("cached_tokens", 0)
                                       for r in results.values()),
        })


if __name__ == "__main__":
    main()
