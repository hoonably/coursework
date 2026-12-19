"""Build the three offline replays or run one fresh Coreutils 21 trial."""

import contextlib
import hashlib
import json
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / "src2"
sys.path.insert(0, str(SRC))
import compact
import history_context as study
import rounds
from verify import references, score_filters

CASES = ("Cli-37", "Csv-16", "21")
CALLS = ("live-mutants0", "live-tests0", "review", "mutants1", "tests1")


def emit(**event):
    print(json.dumps(event), flush=True, file=sys.__stdout__)


def stream(folder, name, task, data, check):
    """Stream the same JSON request built by rounds.ask, without retries or cache."""
    prompt = rounds.GOAL + task + "\n" + json.dumps(data, separators=(",", ":"))
    key = (Path.home() / ".config/openai/api-key").read_text().strip()
    body = {
        "model": "gpt-6.2-sol",
        "input": prompt,
        "store": False,
        "stream": True,
        "service_tier": "fast",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 5000,
        "text": {"format": {"type": "json_object"}},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        json.dumps(body).encode(),
        {"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    emit(start=name)
    start = time.monotonic()
    chunks = []
    response = None
    with urllib.request.urlopen(req, timeout=120) as f:
        for line in f:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if event["type"] == "response.output_text.delta":
                chunks.append(event["delta"])
                emit(delta=event["delta"])
            elif event["type"] == "response.completed":
                response = event["response"]
                break
    if not response or response.get("service_tier") != "fast":
        raise RuntimeError("Incomplete Fast response")
    raw = "".join(chunks)
    answer = json.loads(raw)
    if not isinstance(answer, dict) or not check(answer):
        raise ValueError("Invalid answer")
    receipt = {
        "answer": answer,
        "elapsed": time.monotonic() - start,
        "usage": response["usage"],
        "tier": response["service_tier"],
        "digest": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    rounds.write(folder / (name + ".json"), receipt)
    emit(
        step=name,
        seconds=receipt["elapsed"],
        tokens=receipt["usage"]["total_tokens"],
        raw=raw,
    )
    return answer


def collect(x, record, base, folder):
    """Score only after both schedules and observations are frozen."""
    _, raw, pre, post, labels = references(x["c"])
    truth = {
        (m, t)
        for m, row in labels.items()
        for t in row["witnesses"]
        if raw["original"].get(t) is not None
    }
    stages = []
    split = record["probe"]
    for i, seq in enumerate((record["pairs"][:split], record["pairs"][split:]), 1):
        r = rounds.read(folder / f"live-{i}.json")
        assert rounds.schedule(x, seq) == r["tests"]
        obs = rounds.observations(x, seq, r)
        rows = []
        for (m, t), code in obs.items():
            mid, tid = x["rows"][m]["id"], x["ts"][t]
            valid = (
                (mid, tid) in truth
                and r["original"].get(tid) == post["original"][tid]
                and r["mutants"][mid]["outcomes"].get(tid)
                == post["mutants"][mid]["outcomes"][tid]
            )
            rows.append([m, t, code, int(valid)])
        assert (
            sum(a[3] for a in rows)
            == score_filters(pre, post, r)["observed_witness_pairs"]
        )
        stages.append({"rows": rows, "seconds": r["wall_seconds"]})
    assert [list(p) for p in record["shown"]] == [
        row[:2] for row in stages[0]["rows"] if rounds.hit(row[2])
    ]
    calls = []
    for name in CALLS:
        r = rounds.read(
            (base if name.startswith("live-") else folder) / (name + ".json")
        )
        calls.append(
            {
                "name": name,
                "answer": r["answer"],
                "seconds": r["elapsed"],
                "tokens": r["usage"]["total_tokens"],
            }
        )
    mutants = []
    for m, r in enumerate(x["rows"]):
        line = (
            r["context"].splitlines()[2] if len(r["context"].splitlines()) >= 3 else ""
        )
        col = r["column"]
        ok = line[col : col + len(r["original"])] == r["original"]
        mutants.append(
            {
                "file": Path(r["file"]).name,
                "line": r["line"],
                "function": r["function"],
                "old": r["original"],
                "new": r["replacement"],
                "before": line[:col].lstrip() if ok else "",
                "after": line[col + len(r["original"]) :] if ok else "",
                "kills": len(x["killed"][m]),
                "known": len(x["known"][m]),
            }
        )
    return {
        "key": x["c"]["case"],
        "eligible": len(x["ms"]),
        "tests": [s.split("#")[-1] for s in x["ts"]],
        "mutants": mutants,
        "patch": x["patch"][0],
        "calls": calls,
        "stages": stages,
        "known": len(truth),
    }


def fresh(dest):
    # This runs in its own subprocess. Only the API transport is replaced.
    start = time.monotonic()
    study.RUN = dest
    compact.ask = study.ask = stream
    c = next(c for c in study.study.cases() if c["case"] == "21")
    folder = dest / "relevant" / "21"
    with tempfile.TemporaryDirectory() as tmp:
        x = dict(compact.init(c), folder=folder, tmp=Path(tmp))
        try:
            compact.first(x)
            emit(start="probe", count=len(x["pairs"]))
            compact.cpu(x, 1)
            x["obs"] = rounds.observations(x, x["pairs"], x["one"])
            emit(
                step="probe",
                seconds=x["one"]["wall_seconds"],
                hits=sum(map(rounds.hit, x["obs"].values())),
                count=len(x["obs"]),
            )
            record = study.decide(x, "relevant")
            x["next"] = record["pairs"][record["probe"] :]
            emit(start="run", count=len(x["next"]))
            compact.cpu(x, 2)
        except Exception:
            if "runner" in x:
                x["runner"].close()
            raise
    result = collect(x, record, folder, folder)
    emit(step="run", seconds=result["stages"][1]["seconds"], count=len(x["next"]))
    emit(result=result, wall=time.monotonic() - start)


def build():
    # Replay only. Read the tracked receipts, never call an API on a cache miss.
    def deny(*args, **kwargs):
        raise RuntimeError("Offline export cannot access the network")

    urllib.request.urlopen = deny
    cases = {c["case"]: c for c in study.study.cases()}
    expected = rounds.read(SRC / "context-study/results.json")["arms"]["relevant"][
        "cases"
    ]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        study.BASE = Path(tmp) / "first"
        study.RUN = Path(tmp) / "second"
        for src, dst in [
            (SRC / "paper-runs.tar.gz", study.BASE),
            (SRC / "context-study/runs.tar.gz", study.RUN),
        ]:
            with tarfile.open(src) as z:
                z.extractall(dst, filter="data")
        for key in CASES:
            x = study.frozen(cases[key])
            record = study.decide(x, "relevant", offline=True)
            data = collect(x, record, study.BASE / key, study.RUN / "relevant" / key)
            a, b = data["stages"]
            row = expected[key]
            assert (
                len(a["rows"]),
                len(a["rows"] + b["rows"]),
                sum(p[3] for p in a["rows"] + b["rows"]),
                data["known"],
            ) == (row["probes"], row["scheduled"], row["hits"], row["w"])
            assert all(bool(p[3]) == rounds.hit(p[2]) for p in a["rows"] + b["rows"])
            results.append(data)
    (HERE / "paper-data.js").write_text(
        "// Generated by paper.py from the frozen study.\nconst cases = "
        + json.dumps(results, separators=(",", ":"))
        + ";\n"
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--build"]:
        build()
    elif len(sys.argv) == 3 and sys.argv[1] == "--live":
        try:
            with contextlib.redirect_stdout(sys.stderr):
                fresh(Path(sys.argv[2]))
        except urllib.error.HTTPError as e:
            emit(error=f"OpenAI HTTP {e.code}")
            raise
        except Exception as exc:
            emit(error=type(exc).__name__)
            raise
    else:
        raise SystemExit("Use --build or --live OUTPUT_DIR")
