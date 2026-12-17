"""Reserve the four physical GPUs for a planner group."""

import fcntl
import os
import subprocess
from pathlib import Path


def reserve(locks, host, size=4):
    physical = tuple(int(i) for i in os.environ["PAPER_GPU_IDS"].split(","))
    if len(physical) != size or len(set(physical)) != size:
        raise ValueError(f"Expected {size} distinct GPU indices")
    devices = dict(
        tuple(part.strip() for part in line.split(","))
        for line in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
        ).splitlines()
    )
    selected = tuple(devices[str(i)] for i in physical)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(selected)
    for i in physical:
        lock = locks.enter_context(open(f"/tmp/cosmos-policy-gpu-{i}.lock", "a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True
    )
    for line in active.splitlines():
        uid, pid = (part.strip() for part in line.split(","))
        if uid not in selected:
            continue
        proc = Path("/proc") / pid
        try:
            parent_pid = next(
                s.split()[1] for s in (proc / "status").read_text().splitlines() if s.startswith("PPid:")
            )
            parent = Path("/proc") / parent_pid
            cmd = (parent / "cmdline").read_bytes().split(b"\0")
            known_idle = (
                proc.stat().st_uid == parent.stat().st_uid == os.getuid()
                and (parent / "cwd").resolve().name == "gpu_idle"
                and any(part.rsplit(b"/", 1)[-1] == b"gpu_dummy.py" for part in cmd)
            )
        except FileNotFoundError:
            continue
        if not known_idle:
            raise RuntimeError(f"{host} GPU {uid} has compute process {pid}")
