"""Fresh inference over the two fixed, blinded demonstration inputs."""

import argparse
import hashlib
import json
import math
import os
import sys
from functools import cache
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
SOL_INSTRUCTIONS = "Classify only the supplied source. No tools or memory."


@cache
def sol_request():
    """Read the fixed API replay and verify the blinded request it captures."""
    trace = json.loads((HERE / "traces/sol-api.json").read_bytes())
    prompt = trace["prompt"]
    if hashlib.sha256(prompt.encode()).hexdigest() != trace["prompt_sha256"]:
        raise ValueError("The fixed Sol prompt checksum does not match.")
    packet = json.loads(prompt.splitlines()[-1])
    candidates = sorted(packet["candidates"])
    schema = {
        "type": "object",
        "properties": {"ranking": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "enum": candidates},
                "tier": {"type": "integer", "enum": list(range(5))},
            },
            "required": ["id", "tier"],
            "additionalProperties": False,
        }}},
        "required": ["ranking"],
        "additionalProperties": False,
    }
    signature = json.dumps(
        [trace["model"], trace["reasoning_effort"], prompt, schema],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    if hashlib.sha256(signature.encode()).hexdigest() != trace["request_signature_sha256"]:
        raise ValueError("The fixed Sol request signature does not match.")
    return trace, packet, schema


def api_stream(model_name, service_tier=None):
    """Use the server operator's explicitly selected Responses API model."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAI_API_KEY on the demo server to use the API provider.")
    trace, _, schema = sol_request()
    body = {"model": model_name, "input": trace["prompt"], "instructions": SOL_INSTRUCTIONS,
            "reasoning": {"effort": trace["reasoning_effort"]}, "stream": True,
            "store": False, "tools": [], "text": {"format": {"type": "json_schema",
            "name": "mutant_ranking", "strict": True, "schema": schema}}}
    if service_tier:
        body["service_tier"] = service_tier
    request = Request("https://api.openai.com/v1/responses", json.dumps(body).encode(),
                      {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    yield {"type": "phase", "phase": "connecting"}
    try:
        response = urlopen(request, timeout=180)
    except HTTPError as exc:
        try:
            error = json.load(exc).get("error") or {}
        except ValueError:
            error = {}
        marker = error.get("code") or error.get("type")
        detail = f" ({marker})" if marker else ""
        if error.get("param") == "service_tier":
            detail += " The requested service tier was rejected."
        raise RuntimeError(f"Responses API returned HTTP {exc.code}{detail}.") from exc
    with response:
        yield {"type": "phase", "phase": "generating"}
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            event = json.loads(data)
            kind = event["type"]
            if kind == "response.output_text.delta" and event.get("delta"):
                yield {"type": "delta", "text": event["delta"]}
            elif kind == "response.completed":
                result = event["response"]
                usage = result.get("usage") or {}
                yield {"type": "usage", "model_name": result.get("model"),
                       "service_tier": result.get("service_tier"),
                       "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")}
                return
            elif kind in ("response.failed", "response.incomplete", "error", "response.refusal.done"):
                raise RuntimeError(f"Responses API ended the ranking request ({kind}).")
    raise RuntimeError("Responses API closed the stream before completing the ranking.")


def interpret(model, output):
    answer = json.loads(output)
    if model == "sol":
        trace, packet, _ = sol_request()
        candidates = packet["candidates"]
        alias = trace["featured_candidate"]
        rows = answer["ranking"]
        if (not isinstance(rows, list) or len(rows) != len(candidates)
                or {r["id"] for r in rows} != candidates.keys()
                or any(type(r["tier"]) is not int or not 0 <= r["tier"] <= 4 for r in rows)):
            raise ValueError("The model did not rank every blinded candidate exactly once with a valid tier.")
        rank, row = next((i, r) for i, r in enumerate(rows, 1) if r["id"] == alias)
        return {"alias": alias, "rank": rank, "tier": row["tier"]}
    archive = json.loads((HERE / "traces/qwen.json").read_bytes())
    alias, index = archive["alias"], archive["test_group_index"]
    sys.path.insert(0, str(HERE.parent / "src/ours/qwen_sweep"))
    from blind_order import ordered_tests

    groups = json.loads(archive["prompt"])["test_groups"]
    group_grades = list(map(int, answer[alias]))
    grades = {test: grade for group, grade in zip(groups, group_grades, strict=True)
              for test in group["tests"]}
    order = ordered_tests(grades, grades)
    return {"alias": alias, "group": index + 1, "grade": int(answer[alias][index]),
            "group_grades": group_grades,
            "test": archive["test"], "rank": order.index(archive["test"]) + 1, "total_tests": len(order),
            "budget_5": math.ceil(len(order) * .05), "budget_10": math.ceil(len(order) * .10)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=("gpu", "api"))
    parser.add_argument("--events-fd", type=int, required=True)
    parser.add_argument("--api-model")
    parser.add_argument("--api-service-tier")
    args = parser.parse_args()
    with os.fdopen(args.events_fd, "w", encoding="utf-8", buffering=1) as events:
        try:
            # Keep vLLM process logs separate from the model's visible output.
            os.set_inheritable(events.fileno(), False)
            if args.provider == "gpu":
                from qwen_live import stream_qwen
                stream = stream_qwen()
            else:
                stream = api_stream(args.api_model, args.api_service_tier)
            pieces = []
            for event in stream:
                if event["type"] == "delta":
                    pieces.append(event["text"])
                print(json.dumps(event), file=events)
            summary = interpret("qwen" if args.provider == "gpu" else "sol", "".join(pieces))
            print(json.dumps({"type": "finished", "summary": summary}), file=events)
        except Exception as exc:
            print(json.dumps({"type": "error", "message": str(exc)[:600] or type(exc).__name__}), file=events)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
