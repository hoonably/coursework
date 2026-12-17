"""Replay logged commands only. No render context or network calls."""

import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import rc_sim
from protocol import load, save
from study import configure

ROOT = Path(__file__).resolve().parent


def run(rc, config, name, m):
    dst = ROOT / "traces" / (name + "_" + m + ".json")
    if dst.is_file():
        return
    f = ROOT / "logs" / name / (m + ".json") if m != "swap" else ROOT / "out" / (name + ".json")
    r = load(f)
    mug = r["task"] == "CoffeeSetupMug"
    cfg = replace(config, task_name=r["task"])
    t = time.time()
    env, _, text, solved = rc_sim.reset(rc, cfg, r["seed"], r["episode"], render=False)
    try:
        assert not solved and r["fingerprint"] == rc_sim.fingerprint(env), name
        eef = env.robots[0].eef_site_id["right"]
        if mug:
            obj = env.obj_body_id["obj"]
            target = env.sim.model.site_name2id(
                env.coffee_machine.naming_prefix + "receptacle_place_site"
            )
            initial = env.sim.data.body_xpos[obj].copy()
            site = env.sim.data.site_xpos[target].copy()
        states = []
        flags = []
        successful_at = None
        for d in r["decisions"]:
            for act in d["executed_actions"]:
                env.step(rc_sim.padded(env, act))
                win = bool(env._check_success())
                if win and successful_at is None:
                    successful_at = len(states) + 1
                xyz = env.sim.data.site_xpos[eef].copy()
                states.append(xyz.tolist())
                if mug:
                    pos = env.sim.data.body_xpos[obj].copy()
                    grasp = bool(env._check_grasp(env.robots[0].gripper, env.objects["obj"]))
                    xy = np.linalg.norm(pos[:2] - site[:2])
                    dz = abs(pos[2] - site[2])
                    reach = np.linalg.norm(xyz - pos)
                    assert win == bool(xy < 0.04 and dz < 0.1 and reach > 0.25)
                    flags.append([*pos.tolist(), int(grasp), float(xy), float(dz), float(reach)])
        expected = r["steps"] if r["success"] else None
        row = dict(
            name=name,
            mode=m,
            expected=expected,
            observed=successful_at,
            match=successful_at == expected,
            length=len(states),
            eef=states,
            seed=r["seed"],
            fingerprint=r["fingerprint"],
        )
        assert len(states) == r["steps"]
        if mug:
            row.update(pose=flags, target=site.tolist(), initial=initial.tolist())
        save(dst, row)
        print(
            "TRACE",
            name,
            m,
            row["match"],
            expected,
            successful_at,
            round(time.time() - t, 1),
            flush=True,
        )
    finally:
        env.close()


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    rc, cfg = configure(Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"]).parent)
    from robosuite.environments.base import MujocoEnv

    old = MujocoEnv._reset_internal

    def reset_forward(obj):
        if not getattr(obj.sim, "_forward_for_context", False):
            obj.sim.forward()
            obj.sim._forward_for_context = True
        return old(obj)

    MujocoEnv._reset_internal = reset_forward
    choices = [
        (p.name, m)
        for p in sorted((ROOT / "logs").iterdir())
        for m in ["full", "value", "action", "future"]
    ]
    choices.extend((p.stem, "swap") for p in sorted((ROOT / "out").glob("*.json")))
    for name, m in choices:
        run(rc, cfg, name, m)
        if not load(ROOT / "traces" / f"{name}_{m}.json")["match"]:
            raise RuntimeError(f"Simulator mismatch {name}, {m}")


if __name__ == "__main__":
    main()
