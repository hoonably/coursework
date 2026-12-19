"""Fresh local Qwen control using the existing blinded group packets and native runner."""

import json
import time
import urllib.request
from itertools import cycle

import baselines as control

endpoints = cycle(range(19340, 19344))


def query(job):
    key, (packet, schema) = job
    body = {
        "model": "qwen",
        "temperature": 0,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": control.groups.FILTER},
            {"role": "user", "content": json.dumps(packet, separators=(",", ":"))},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "grades", "strict": True, "schema": schema},
        },
    }
    port = next(endpoints)
    start = time.monotonic()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        response = json.load(r)
    answer = json.loads(response["choices"][0]["message"]["content"])
    control.groups.validate(schema, answer)
    control.write(
        control.DEST / "answers" / (key + ".json"),
        {
            "answer": answer,
            "usage": response["usage"],
            "port": port,
            "seconds": time.monotonic() - start,
        },
    )
    return answer


if __name__ == "__main__":
    control.query = query
    control.run("group")
