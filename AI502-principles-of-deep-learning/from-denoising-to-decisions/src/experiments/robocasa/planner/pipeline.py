"""Run the paired planner protocol. Only calibration can use concurrent replicas."""

import argparse
import fcntl
import multiprocessing as mp
import os
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import worker
from calibration import calibration_pool, slots
from design import NATIVE, total, validate
from evaluation import summarize_start
from gpu import reserve
from joint_data import GROUPS, OUT, ROOT, action_bank, cache, motion, validate_joint
from joint_worker import joint_worker
from protocol import (
    EVALUATION,
    cal_cases,
    fetch,
    load,
    publish,
    round_cases,
    save,
    single_plans,
    summarize,
)
from select_only import calibrate
from study import calibration_case, configure, run_trial, validate_native


def cases(host):
    return [
        (task, e)
        for k in range(10)
        for i, (task, e) in enumerate(round_cases(k))
        if (i + k) % 2 == int(host == "uai")
    ]


def open_planner(stack, slot, joint):
    rc, cfg = configure(Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"]).parent)
    cfg.parallel_timeout = 900
    path = ROOT / "requests" / f"slot-{slot}.json"
    with patch.object(worker, "worker", joint_worker if joint else worker.worker):
        planner = worker.Planner(cfg, path)
    stack.callback(planner.close)
    return rc, cfg, planner


def handler(engine, joint):
    rc, cfg, planner = engine

    def handle(task):
        if joint:
            cache(planner, *task)
        else:
            calibration_case(rc, cfg, planner, ROOT, task, cal_cases()[task])
        print("calibrated", task, flush=True)

    return handle


def replica(stack, slot, joint):
    return handler(open_planner(stack, slot, joint), joint)


def search_only(host, engine, indices):
    ids = [i for i in indices if not (ROOT / "calibration" / f"{i:02d}.json").exists()]
    if ids:
        with calibration_pool(handler(engine, False), replica, False) as dispatch:
            dispatch(ids)
    rows = [load(ROOT / "calibration" / f"{i:02d}.json") for i in indices]
    if host == "juyu":
        publish(host, ROOT, "calibration.json", rows)
    else:
        provisional = calibrate(rows + fetch(host, ROOT, "calibration.json"), ROOT)
        publish(host, ROOT, "provisional.json", provisional)
    provisional = fetch(host, ROOT, "provisional.json")
    checks = validate_native(*engine, ROOT, rows, provisional)
    if host == "juyu":
        publish(host, ROOT, "checked.json", checks)
    else:
        peer = fetch(host, ROOT, "checked.json")
        for stage, count in checks.items():
            if count + peer[stage] > 2:
                provisional["single_stages"][stage] = NATIVE[stage]
                provisional["selected"][stage]["direct_replay_rejected"] = True
        provisional.update(modes=single_plans(provisional["single_stages"]), aliases={})
        publish(host, ROOT, "only-selection.json", provisional)
    return fetch(host, ROOT, "only-selection.json")


def search_joint(host, engine, indices, base):
    import select_joint

    tasks = [
        (i, m)
        for i in indices
        for m in action_bank()
        if not (OUT / "raw" / str(i) / f"{m}.json").exists()
    ]
    if tasks:
        with calibration_pool(handler(engine, True), replica, True) as dispatch:
            dispatch(tasks)
    for i in indices:
        motion(*engine, i)
    if host == "juyu":
        # Each scene belongs to exactly one host. Transfer only completed score caches.
        for i in indices:
            publish(
                host,
                ROOT,
                f"cache-{i}.json",
                [load(OUT / "cache" / str(i) / f"{m}.json") for m in action_bank()],
            )
    else:
        for i in range(0, 20, 2):
            for r in fetch(host, ROOT, f"cache-{i}.json"):
                save(OUT / "cache" / str(i) / f"{r['mask']}.json", r)
        select_joint.main()
        publish(host, ROOT, "joint-grids.json", load(OUT / "selection.json"))
    grids = fetch(host, ROOT, "joint-grids.json")
    plans = dict(base["modes"])
    for g in GROUPS:
        chosen = grids["groups"][g]["selected"]
        plan = chosen["plan"]
        validate(plan)
        assert total(plan) == chosen["calls"]
        assert all(tuple(plan[s]) == NATIVE[s] for s in NATIVE if s not in g.split("+"))
        plans[g] = plan
    counts = validate_joint(engine[2], indices, plans)
    if host == "juyu":
        publish(host, ROOT, "joint-checked.json", counts)
    else:
        peer = fetch(host, ROOT, "joint-checked.json")
        for g in GROUPS:
            if peer[g] + counts[g] > grids["groups"][g]["selected"]["above"]:
                raise ValueError(f"Native validation exceeded the bound for {g}")
        publish(host, ROOT, "joint-ready.json", plans)
    assert fetch(host, ROOT, "joint-ready.json") == plans
    return dict(base, modes=plans, joint=grids)


def evaluate(host, engine, selection, joint):
    # Only one planner exists at this point. Never time concurrent calibration.
    root = OUT if joint else ROOT
    path = root / "evaluation-plans.json"
    if path.exists() and load(path) != selection["modes"]:
        raise RuntimeError("Plan mismatch. Use a new workspace.")
    save(path, selection["modes"])
    save(root / "selected.json", selection)
    names = GROUPS if joint else tuple(selection["modes"])
    rc, cfg, planner = engine
    panel = []
    for i, (task, episode) in enumerate(cases(host)):
        k = (episode + EVALUATION.index(task)) % len(names)
        for name in names[k:] + names[:k]:
            run_trial(rc, cfg, planner, root, name, selection["modes"][name], task, episode)
        panel.extend(summarize_start(rc, cfg, root, task, episode, selection["modes"]))
        save(root / "status.json", dict(host=host, phase="evaluation", states=i + 1, total=75))
    record = dict(rows=panel, selection_sha256=sha256((root / "selected.json").read_bytes()).hexdigest())
    save(root / "panel.json", record)
    tag = "joint" if joint else "only"
    if host == "juyu":
        publish(host, ROOT, tag + "-panel.json", record)
    else:
        peer = fetch(host, ROOT, tag + "-panel.json", timeout=86400)
        assert peer["selection_sha256"] == record["selection_sha256"]
        save(root / "peer-panel.json", peer)
        rows = panel + peer["rows"]
        summary = summarize(rows, selection)
        assert len(rows) == 150 * len(selection["modes"]) and summary["paired_states"] == 150
        first = {(r["task"], r["episode"]): r for r in rows if r["mode"] == "full"}
        assert len(first) == len({r["fingerprint"] for r in first.values()}) == 150
        for name, metrics in summary["modes"].items():
            matches = [r for r in rows if r["mode"] == name]
            metrics["same_first_winner"] = sum(
                r["first_winner"] == first[r["task"], r["episode"]]["first_winner"] for r in matches
            )
            metrics["mean_gap_mm"] = sum(r["gap_mm"] for r in matches) / 150
        publish(host, ROOT, tag + "-summary.json", summary)
    save(root / "summary.json", fetch(host, ROOT, tag + "-summary.json", timeout=86400))
    save(root / "status.json", dict(phase="complete", states=150))


def run(host, phase):
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    mp.set_start_method("spawn", force=True)
    assert len(set(cal_cases())) == 20 and total(NATIVE) == 224
    a, b = set(cases("juyu")), set(cases("uai"))
    assert len(a) == len(b) == 75 and not a & b and len(a | b) == 150
    print(f"{host}: 10 calibration scenes, {slots()} search slots, 75 starts, 1 timed planner")
    if phase == "preflight":
        configure(Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"]).parent)
        return
    with ExitStack() as lock:
        fcntl.flock(lock.enter_context((ROOT / "run.lock").open("a")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        reserve(lock, host)
        indices = list(range(int(host == "uai"), 20, 2))
        for joint in [False, True] if phase == "all" else [phase == "joint"]:
            if joint and not (ROOT / "summary.json").is_file():
                raise RuntimeError("Run only first in the same staged workspace.")
            with ExitStack() as stack:
                engine = open_planner(stack, 0, joint)
                if joint:
                    selection = search_joint(host, engine, indices, load(ROOT / "selected.json"))
                else:
                    selection = search_only(host, engine, indices)
                evaluate(host, engine, selection, joint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=["juyu", "uai"])
    parser.add_argument("phase", choices=["preflight", "only", "joint", "all"])
    args = parser.parse_args()
    run(args.host, args.phase)
