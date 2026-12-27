"""Coordinate the two four-GPU hosts and publish the auditable final summary."""

import fcntl
import os
import json
from pathlib import Path
import subprocess
from time import sleep, time

import numpy as np

from design import ACTION, NATIVE, total, uniform_control
from select_single import search

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "output"
MIRROR = ROOT / "uai-results"
REMOTE = f"{os.environ['PAPER_REMOTE_HOST']}:{os.environ['PAPER_REMOTE_RUNS']}/{ROOT.name}/output"
REFERENCE = ROOT.parent / "aloha-action/reference.json"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def transfer(command, required):
    deadline = time() + 240
    while True:
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0:
            return True
        if not required:
            return False
        if time() >= deadline:
            raise RuntimeError(result.stderr.strip() or f"rsync exited {result.returncode}")
        sleep(5)


def sync(name, required=False):
    return transfer(["rsync", "-aqr", "--timeout=30", f"{REMOTE}/{name}", str(MIRROR) + "/"], required)


def wait(name):
    while True:
        if (LOCAL / "status.json").exists() and sync("status.json"):
            for p in (LOCAL / "status.json", MIRROR / "status.json"):
                r = read(p)
                if r["state"] == "failed" or time() - r["updated"] > 2400:
                    raise RuntimeError(r)
        if (LOCAL / name).exists() and sync(name):
            return read(LOCAL / name), read(MIRROR / name)
        sleep(4)


def release(name, payload):
    path = LOCAL / name
    payload = json.loads(json.dumps(payload))
    if path.exists() and read(path) != payload:
        raise ValueError(f"Refusing to overwrite the frozen {name}")
    write(path, payload)
    transfer(["rsync", "-ac", "--timeout=30", str(path), f"{REMOTE}/"], True)


def panel(folder, indices):
    sync(folder, True)
    parts = [[read(p) for p in sorted((d / folder).glob("*.json"))] for d in (LOCAL, MIRROR)]
    rows = sorted(parts[0] + parts[1], key=lambda r: r["index"])
    if (
        len(rows) != len(indices)
        or {r["index"] for r in rows} != indices
        or abs(len(parts[0]) - len(parts[1])) > 1
    ):
        raise ValueError(f"Wrong paired panel for {folder}")
    return rows


def summarize(rows, plans):
    def quantile(values):
        return dict(
            mean=float(np.mean(values)),
            p50=float(np.median(values)),
            p95=float(np.quantile(values, 0.95)),
        )

    summaries = {}
    for n, p in plans.items():
        selected = [r["modes"][n] for r in rows]
        if any(r["actual_calls"] != total(p) for r in selected):
            raise ValueError(f"Unexpected measured call count in {n}")
        keys = tuple(selected[0]["timing"])
        timing = {k: quantile([r["timing"][k] for r in selected]) for k in keys}
        summaries[n] = dict(
            calls=total(p),
            candidate_gap_mm=quantile([g for r in selected for g in r["candidate_mm"]]),
            winning_gap_mm=quantile([r["winning_gap_mm"] for r in selected]),
            same_winner=sum(r["modes"][n]["winner"] == r["modes"]["official"]["winner"] for r in rows),
            winning_exceeds_legacy_rerank_tolerance=sum(r["winning_exceeds"] for r in selected),
            timing=timing,
            trace_files=sum(len(r["trace_workers"]) for r in selected),
            trace_bytes=sum(w["trace"]["bytes"] for r in selected for w in r["trace_workers"]),
        )
    for mode in summaries.values():
        mode["p50_speedup"] = (
            summaries["official"]["timing"]["decision_seconds"]["p50"]
            / mode["timing"]["decision_seconds"]["p50"]
        )
    return dict(scenes=len(rows), modes=summaries)


def main():
    MIRROR.mkdir(exist_ok=True)
    dest = ROOT / "combined"
    dest.mkdir(exist_ok=True)

    def status(phase, **extra):
        write(ROOT / "coordinator.json", dict(phase=phase, updated=time(), **extra))

    with (ROOT / "coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status("smoke")
            a, b = wait("smoke.json")
            if a["scene"] != b["scene"] or set(a["modes"]) != set(b["modes"]):
                raise ValueError("Smoke inputs did not match across hosts")
            for n in a["modes"]:
                for k in ("scores", "winner", "hash", "calls"):
                    if a["modes"][n][k] != b["modes"][n][k]:
                        raise ValueError(f"Cross-host smoke mismatch {n}/{k}")
            write(dest / "smoke_both.json", dict(juyu=a, uai=b))
            release("go.json", dict(verified_scene=a["scene"]))
            ref = read(REFERENCE)
            cal = {int(k) for k, r in ref.items() if r["split"] == "cal"}
            evaluation = {int(k) for k, r in ref.items() if r["split"] == "test"}
            status("calibration")
            wait("calibration_done.json")
            prepared = panel("calibration", cal)
            status("cpu_search")
            frontiers, selection = search(prepared, dest, ROOT / "search_value", reject_ambiguous=True)
            write(dest / "frontiers.json", frontiers)
            plans = {
                "official": NATIVE,
                "action-only": ACTION,
                "future-only": {**NATIVE, "future": selection["future"]["mask"]},
                "value-only": {**NATIVE, "value": selection["value"]["mask"]},
            }
            aliases = {}
            for stage, chosen in selection.items():
                control = uniform_control(stage, chosen["mask"])
                variant = stage + "-only"
                if total(control) != total(plans[variant]):
                    raise ValueError("Control changed the selected call budget")
                if control == plans[variant]:
                    aliases[stage + "-uniform"] = variant
                else:
                    plans[stage + "-uniform"] = control
            release("selection.json", dict(plans=plans, by_stage=selection, identical_controls=aliases))
            status("native_validation")
            wait("validation_done.json")
            verified = panel("native_validation", cal)
            for n, s in selection.items():
                count = sum(r["modes"][f"{n}-only"]["exceed"] for r in verified)
                if s["qualified"] and (count != s["lower"] or count > 2):
                    raise ValueError(f"Native calibration rejected the frozen {n} schedule")
            release("evaluate.json", dict(checked_calibration_scenes=len(verified)))
            status("evaluation")
            wait("finished.json")
            rows = panel("evaluation", evaluation)
            write(dest / "summary.json", summarize(rows, plans))
            write(
                dest / "by_task.json",
                {
                    t: summarize([r for r in rows if r["task"] == t], plans)
                    for t in sorted({r["task"] for r in rows})
                },
            )
            status("complete", scenes=len(rows))
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
