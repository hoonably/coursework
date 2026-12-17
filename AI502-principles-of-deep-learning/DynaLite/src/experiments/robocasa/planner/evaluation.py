"""Match the complete episode and replay the first chunk in the same initial state."""

from dataclasses import replace

import numpy as np
from design import total
from joint_data import GROUPS, ROOT
from paths import PathSnapshot
from protocol import load, save
from rc_sim import fingerprint, reset
from study import delta


def summarize_start(rc, config, root, task, episode, plans):
    key = f"{task}-{episode:02d}"
    rows = {}
    for mode, plan in plans.items():
        base = root if mode in GROUPS else ROOT
        row = load(base / "evaluation" / key / f"{mode}.json")
        assert (row["task"], row["episode"], row["mode"]) == (task, episode, mode)
        assert len(row["decisions"]) == len(row["latency"]) > 0
        for d, t in zip(row["decisions"], row["latency"], strict=True):
            assert d["calls"] == total(plan) and 0 < t == d["seconds"] < 1e4
            assert len(d["values"]) == 4 and d["winner"] == int(np.argmax(d["values"]))
            assert np.isfinite(d["values"]).all()
        rows[mode] = row
    record = replay_case(rc, config, task, episode, rows)
    save(root / "first-decision" / f"{key}.json", record)
    return [
        {
            k: r[k]
            for k in (
                "task",
                "episode",
                "mode",
                "success",
                "fingerprint",
                "seed",
                "reset_attempt",
                "elapsed_seconds",
                "latency",
            )
        }
        | dict(first_winner=r["decisions"][0]["winner"], gap_mm=record["modes"][name]["gap_mm"])
        for name, r in rows.items()
    ]


def replay_case(rc, config, task, episode, rows):
    reference = rows["full"]
    signature = (reference["fingerprint"], reference["seed"], reference["reset_attempt"])
    if any((r["fingerprint"], r["seed"], r["reset_attempt"]) != signature for r in rows.values()):
        raise ValueError(f"Schedules do not share a start: {task} {episode}")
    first = {m: row["decisions"][0] for m, row in rows.items()}
    horizon = min(len(row["executed_actions"]) for row in first.values())
    if not 1 <= horizon <= 16:
        raise ValueError(f"Unexpected first chunk length {horizon}")
    cfg = replace(config, task_name=task)
    render = False
    env, _, _, solved = reset(rc, cfg, reference["seed"], episode, render=render)
    if solved or fingerprint(env) != signature[0]:
        env.close()
        render = True
        env, _, _, solved = reset(rc, cfg, reference["seed"], episode, render=render)
    try:
        if solved or fingerprint(env) != signature[0]:
            raise ValueError(f"Could not reproduce initial fingerprint for {task}-{episode:02d}")
        snapshot = PathSnapshot(env)
        memo, paths = {}, {}
        for name, decision in first.items():
            actions = np.asarray(decision["executed_actions"][:horizon])
            if actions.shape != (horizon, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Unexpected executed actions in {task} {episode} {name}")
            token = actions.tobytes()
            if token not in memo:
                memo[token] = snapshot.path(actions)
            paths[name] = memo[token]
        details = {}
        for key, r in rows.items():
            parts = {
                s: [max(worker[s]["seconds"] for worker in d["stages"]) for d in r["decisions"]]
                for s in ("action", "future", "value")
            }
            first_change = next(
                (
                    i
                    for i, (a, b) in enumerate(zip(r["decisions"], reference["decisions"]), 1)
                    if a["executed_actions"] != b["executed_actions"]
                ),
                None,
            )
            details[key] = dict(
                stage_seconds=parts, first_change=first_change, first_scores=first[key]["values"]
            )
        return dict(
            task=task,
            episode=episode,
            fingerprint=signature[0],
            commands=horizon,
            details=details,
            render_reset=render,
            modes={
                m: dict(winner=first[m]["winner"], gap_mm=delta(paths[m], paths["full"])) for m in rows
            },
        )
    finally:
        env.close()
