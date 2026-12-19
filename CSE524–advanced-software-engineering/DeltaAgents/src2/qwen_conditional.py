"""Local Qwen backend for the conditional Sol policy. No external endpoint."""

import hashlib
import json
import os
import sys
import time
import urllib.request
from contextlib import ExitStack
from itertools import cycle
from pathlib import Path
from tempfile import TemporaryDirectory

# Keep local-model output separate from any Sol runs.
root = Path(
    os.environ.get(
        "QWEN_CONDITIONAL_DIR",
        Path(__file__).resolve().parents[1] / ".local/qwen-conditional",
    )
).resolve()
os.environ["DELTA_CONTEXT_DIR"] = str(root)
os.environ["DELTA_RUN_DIR"] = str(root / "initial")

# isort: split
import compact
import history_context as h
import rounds

ports = cycle(range(19340, 19344))


def ask(folder, name, task, data, check):
    prompt = (
        rounds.GOAL
        + task
        + "\n"
        + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    )
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    dest = folder / (name + ".json")
    if dest.exists():
        r = h.read(dest)
        if "history" not in r:
            # Sol serialized non-ASCII characters with JSON escapes.
            payload = rounds.GOAL + task + "\n" + json.dumps(data, separators=(",", ":"))
            digest = hashlib.sha256(payload.encode()).hexdigest()
        assert r["digest"] == digest and check(r["answer"]), dest
        return r["answer"]
    if sys.argv[1] != "run":
        raise FileNotFoundError(dest)
    start = time.monotonic()
    history = []
    for i in range(4):
        port = next(ports)
        body = {
            "model": "qwen",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1024,
            "temperature": [0, 0.3, 0.5, 0.7][i],
            "seed": 42 + i,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        if i and "candidates" in data:
            ids = list(data["candidates"])
            n = min(len(ids), 40)
            shape = {
                "type": "object",
                "properties": {
                    "top": {
                        "type": "array",
                        "items": {"type": "integer", "enum": ids},
                        "minItems": n,
                        "maxItems": n,
                    }
                },
                "required": ["top"],
                "additionalProperties": False,
            }
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "ranking", "schema": shape, "strict": True},
            }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                r = json.load(response)
        except urllib.error.HTTPError as e:
            print(e.read()[:400])
            raise
        history.append({"port": port, "usage": r["usage"]})
        try:
            a = json.loads(r["choices"][0]["message"]["content"])
            if isinstance(a, dict) and check(a):
                h.write(
                    dest,
                    {
                        "digest": digest,
                        "answer": a,
                        "history": history,
                        "elapsed": time.monotonic() - start,
                    },
                )
                return a
        except ValueError:
            pass
        print("retry", dest, i)
    raise ValueError(dest)


def apply(x, verify=False):
    if any(h.hit(s) for s in x["obs"].values()):
        row = h.decide(x, "relevant", offline=verify)
    else:
        seq = h.plan(
            x,
            x["pairs"],
            x["obs"],
            x["prior"],
            0.55,
            2,
            20 if x["plan"]["language"] == "C" else 10,
        )
        h.schedule(x, seq)
        row = {"shown": [], "probe": len(x["pairs"]), "pairs": seq}
        if not verify:
            h.write(x["folder"] / "schedule.json", row)
    x["next"] = row["pairs"][len(x["pairs"]) :]
    assert len(x["next"]) + len(x["pairs"]) == x["b"]
    return row


def run():
    jobs = [h.init(c) for c in h.study.cases()]
    assert (
        len(jobs) == 20
        and sum(x["b"] for x in jobs) == 14038
        and not (h.RUN / "relevant").exists()
    )
    stats = {"infer1": h.batch(jobs, h.first)}
    print(stats)
    with ExitStack() as stack:
        for x in jobs:
            x["folder"] = h.RUN / "relevant" / x["c"]["case"]
            x["tmp"] = Path(stack.enter_context(TemporaryDirectory()))
        stats["cpu1"] = h.batch(jobs, lambda x: h.cpu(x, 1))
        for x in jobs:
            x["obs"] = h.observations(x, x["pairs"], x["one"])
        print(stats)
        stats["infer2"] = h.batch(jobs, apply)
        print(stats)
        stats["cpu2"] = h.batch(jobs, lambda x: h.cpu(x, 2))
    stats["batch_s"] = sum(stats.values())
    h.write(h.RUN / "clock.json", stats)
    print(stats)


def verify():
    from collections import Counter

    from tables import pairs, summarize
    from verify import references, score_filters

    rows = {}
    clock = h.read(h.RUN / "clock.json")
    for c in h.study.cases():
        x = h.init(c)
        h.first(x)
        folder = h.RUN / "relevant" / c["case"]
        x["folder"] = folder
        one = h.read(folder / "live-1.json")
        x["obs"] = h.observations(x, x["pairs"], one)
        shown = {p for p, o in x["obs"].items() if h.hit(o)}
        rec = apply(x, True)
        assert set(map(tuple, rec["shown"])) == shown
        saved = h.read(folder / "schedule.json")
        assert json.loads(json.dumps(rec)) == saved
        _, raw, pre, post, labels = references(c)
        truth = {
            (m, t)
            for m, v in labels.items()
            for t in v["witnesses"]
            if raw["original"].get(t) is not None
        }
        got = set()
        tested = set()
        scheduled = set()
        counts = Counter()
        for part, r in [(x["pairs"], one), (x["next"], h.read(folder / "live-2.json"))]:
            assert r["tests"] == h.schedule(x, part)
            assert not scheduled & pairs(r)
            scheduled.update(pairs(r))
            tested.update(r["tests"])
            sc = score_filters(pre, post, r)
            assert sc["rerun_disagreements"] == 0
            counts.update(
                {
                    z: sc[z]
                    for z in ("scheduled", "rerun_comparable", "rerun_disagreements")
                }
            )
            found = {
                (m, t)
                for m, t in pairs(r) & truth
                if r["original"].get(t) == post["original"][t]
                and r["mutants"][m]["outcomes"].get(t)
                == post["mutants"][m]["outcomes"][t]
            }
            assert len(found) == sc["observed_witness_pairs"]
            got.update(found)
        assert len(scheduled) == x["b"] == counts["scheduled"]
        for name in ["live-mutants0", "live-tests0", "review", "mutants1", "tests1"]:
            initial = name.startswith("live-")
            path = ((h.OUT / c["case"]) if initial else folder) / (name + ".json")
            if not initial and not shown:
                assert not path.exists()
                continue
            receipt = h.read(path)
            counts["requests"] += 1
            if "history" not in receipt:  # Archived Sol Responses API receipt
                counts.update(
                    attempts=receipt["attempts"],
                    input_tokens=receipt["usage"]["input_tokens"],
                    output_tokens=receipt["usage"]["output_tokens"],
                )
                continue
            for response in receipt["history"]:
                counts.update(
                    attempts=1,
                    input_tokens=response["usage"]["prompt_tokens"],
                    output_tokens=response["usage"]["completion_tokens"],
                )
        rows[c["case"]] = dict(
            m=len({m for m, t in got}),
            tested=len(tested),
            hits=len(got),
            w=len(truth),
            positive=len({m for m, t in truth}),
            probes=len(x["pairs"]),
            probe_hits=len(shown),
            **counts,
        )
    out = sum(map(Counter, rows.values()), Counter())
    assert (len(rows), out["w"], out["positive"], out["scheduled"], out["probes"]) == (
        20,
        1153,
        59,
        14038,
        2578,
    )
    assert sum(r["w"] > 0 for r in rows.values()) == 13
    totals = dict(**summarize(rows.values()), **out)
    print(totals, clock)
    h.write(h.RUN / "results.json", {"clock": clock, "totals": totals, "rows": rows})


if __name__ == "__main__":
    if sys.argv[1:] not in (["run"], ["verify"]):
        raise SystemExit("Expected run or verify")
    compact.ask = h.ask = ask
    if sys.argv[1] == "run":
        run()
    verify()
