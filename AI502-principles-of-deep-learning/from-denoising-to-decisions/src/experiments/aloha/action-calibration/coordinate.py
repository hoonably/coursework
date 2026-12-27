"""Gate both GPU teams on a paired smoke and each look-ahead budget."""

import fcntl
import os
import json
from pathlib import Path
import subprocess
from time import sleep, time
from analysis import aggregate_round, decision, summarize

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "output"
MIRROR = ROOT / "uai-results"
REMOTE = f"{os.environ['PAPER_REMOTE_HOST']}:{os.environ['PAPER_REMOTE_RUNS']}/{ROOT.name}/output"


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def pull(name, required=False):
    return (
        subprocess.run(
            ["rsync", "-aqr", "--timeout=120", f"{REMOTE}/{name}", str(MIRROR) + "/"],
            check=required,
            capture_output=not required,
        ).returncode
        == 0
    )


def wait(name):
    while True:
        if (LOCAL / "status.json").exists() and pull("status.json"):
            for s in (read(LOCAL / "status.json"), read(MIRROR / "status.json")):
                if s["state"] in ("failed", "stopped") or time() - s["updated"] > 2400:
                    raise RuntimeError(s)
        if (LOCAL / name).exists() and pull(name):
            return read(LOCAL / name), read(MIRROR / name)
        sleep(2)


def freeze(name, data):
    if (LOCAL / name).exists() and read(LOCAL / name) != data:
        raise ValueError(f"Frozen decision changed: {name}")
    write(LOCAL / name, data)
    subprocess.run(["rsync", "-ac", "--timeout=120", str(LOCAL / name), f"{REMOTE}/"], check=True)


def main():
    MIRROR.mkdir(exist_ok=True)

    def status(phase, **kw):
        write(ROOT / "coordinator.json", dict(phase=phase, updated=time(), **kw))

    with (ROOT / "coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status("smoke")
            a, b = wait("smoke.json")
            if (
                a["scene"] != b["scene"]
                or a["tolerances_mm"] != b["tolerances_mm"]
                or set(a["checks"]) != set(b["checks"])
            ):
                raise ValueError("Smoke pairing mismatch")
            for n, x in a["checks"].items():
                y = b["checks"][n]
                for k in (
                    "action_hash",
                    "action_calls_per_gpu",
                    "scores",
                    "winner",
                    "actual_total_calls",
                ):
                    if x.get(k) != y.get(k):
                        raise ValueError(f"Smoke mismatch {n} {k}")
            write(ROOT / "smoke_both.json", dict(juyu=a, uai=b))
            freeze("go.json", dict(validated_scene=a["scene"]))
            ref = read(ROOT / "reference.json")
            cal = {int(k) for k, r in ref.items() if r["split"] == "cal"}
            rounds = []
            for count in range(1, 11):
                status("calibration", budget=count)
                record = aggregate_round(wait(f"round_{count:02}.json"), cal)
                rounds.append(record)
                write(ROOT / "frontier.json", rounds)
                d = decision(rounds)
                if d["stop"]:
                    freeze("selection.json", d)
                freeze(f"decision_{count:02}.json", d)
                if d["stop"]:
                    break
            status("evaluation", **d)
            wait("finished.json")
            pull("evaluation", required=True)
            panels = {
                h: [read(p) for p in sorted((folder / "evaluation").glob("*.json"))]
                for h, folder in (("juyu", LOCAL), ("uai", MIRROR))
            }
            rows = panels["juyu"] + panels["uai"]
            if len(rows) != 165 or {r["index"] for r in rows} != {
                int(k) for k, r in ref.items() if r["split"] == "test"
            }:
                raise ValueError("Held-out panel incomplete")
            dst = ROOT / "combined"
            dst.mkdir(exist_ok=True)
            write(dst / "summary.json", summarize(rows))
            write(dst / "by_host.json", {k: summarize(v) for k, v in panels.items()})
            write(
                dst / "by_task.json",
                {t: summarize([r for r in rows if r["task"] == t]) for t in {r["task"] for r in rows}},
            )
            status("complete", scenes=165, **d)
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
