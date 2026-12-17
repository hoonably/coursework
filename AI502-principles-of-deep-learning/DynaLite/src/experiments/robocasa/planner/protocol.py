"""Independent calibration and matched 150-start panel."""

import json
import os
import subprocess
from pathlib import Path
from shlex import quote
from statistics import median
from time import sleep, time

from design import NATIVE, STAGES, total

RUN_NAME = "robocasa"
CALIBRATION = ("PnPCabToCounter", "CloseDrawer", "TurnOffStove", "CoffeePressButton", "OpenSingleDoor")
EVALUATION = ("CoffeeSetupMug", "PnPCounterToMicrowave", "TurnOnStove")
ACTION_REDRAWS = (410003, 520019, 630043, 740057, 850061, 960077, 1070081, 1180097)
FINE = {"future": (3, 5, 9), "value": (3, 3, 5, 7, 9) * 3}
assert not set(CALIBRATION) & set(EVALUATION)


def cal_cases():
    return [
        (task, 10 * layout + 1, (task_idx + layout) % 3 * 4)
        for task_idx, task in enumerate(CALIBRATION)
        for layout in range(5)
        if layout != task_idx
    ]


def round_cases(slot):
    return [(task, layout * 10 + slot) for layout in range(5) for task in EVALUATION]


def single_plans(chosen):
    return {"full": NATIVE, **{s: {**NATIVE, s: chosen[s]} for s in STAGES}}


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, allow_nan=False))
    os.replace(temp, path)


def remote(command, data=None):
    while True:
        try:
            result = subprocess.run(
                [
                    "ssh",
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    os.environ["PAPER_REMOTE_HOST"],
                    command,
                ],
                input=data,
                text=True,
                check=False,
                capture_output=True,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            sleep(12)
            continue
        if result.returncode == 255:
            sleep(12)
            continue
        if result.returncode:
            raise RuntimeError(f"Coordinator transfer failed: {result.stderr[-900:]}")
        return result.stdout


def publish(host, directory, name, rows):
    if host == "uai":
        save(directory / "shared" / name, rows)
    else:
        root = quote(str(Path(os.environ["PAPER_REMOTE_RUNS"]) / RUN_NAME / "shared"))
        remote(
            f"mkdir -p {root} && cat > {root}/{name}.part && mv {root}/{name}.part {root}/{name}",
            data=json.dumps(rows, allow_nan=False),
        )


def fetch(host, directory, name, timeout=86400):
    started = time()
    while time() - started < timeout:
        if host == "uai":
            path = directory / "shared" / name
            if path.exists():
                return load(path)
        else:
            root = quote(str(Path(os.environ["PAPER_REMOTE_RUNS"]) / RUN_NAME / "shared"))
            if payload := remote(f"if test -f {root}/{name}; then cat {root}/{name}; fi"):
                return json.loads(payload)
        sleep(8)
    raise RuntimeError(f"Timed out waiting for {name}")


def summarize(rows, selection):
    grouped = {}
    for row in rows:
        key = (row["task"], row["episode"])
        group = grouped.setdefault(key, {})
        if row["mode"] in group:
            raise RuntimeError(f"Duplicate result {key} {row['mode']}")
        group[row["mode"]] = row
    if any(set(row) != set(selection["modes"]) for row in grouped.values()):
        raise RuntimeError("Unmatched result panel")
    baselines = [row["full"] for row in grouped.values()]
    native_p50 = median(x for item in baselines for x in item["latency"])
    sums = {}
    for mode, plan in selection["modes"].items():
        values = [row[mode] for row in grouped.values()]
        p50 = median(x for row in values for x in row["latency"])
        gains = sum(item["success"] and not ref["success"] for item, ref in zip(values, baselines))
        losses = sum(ref["success"] and not item["success"] for item, ref in zip(values, baselines))
        sums[mode] = {
            "nfe": total(plan),
            "successes": sum(r["success"] for r in values),
            "trials": len(values),
            "p50_seconds": p50,
            "speedup": native_p50 / p50,
            "gain": gains,
            "loss": losses,
            "by_task": {
                task: {
                    "successes": sum(r["success"] for r in values if r["task"] == task),
                    "trials": sum(r["task"] == task for r in values),
                }
                for task in EVALUATION
            },
        }
    return dict(paired_states=len(grouped), aliases=selection["aliases"], modes=sums)
