"""Deterministic RoboCasa snapshots and physical gripper-path counterfactuals."""

import hashlib
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np

REPLAY_STATE_ATOL = 1e-9


def fingerprint(env):
    return hashlib.sha256(env.sim.get_state().flatten().tobytes()).hexdigest()


def padded(env, action):
    a = np.asarray(action)
    if a.shape == (7,) and env.action_dim == 12:
        a = np.concatenate([a, np.asarray([0.0, 0.0, 0.0, 0.0, -1.0])])
    if a.shape != (env.action_dim,):
        raise RuntimeError(f"Unexpected RoboCasa action shape {a.shape}")
    return a


def reset(rc, cfg, seed, episode, render):
    make = rc.robosuite.make

    def no_cameras(**kwargs):
        kwargs.update(has_offscreen_renderer=False, use_camera_obs=False)
        return make(**kwargs)

    rc.set_seed_everywhere(seed)
    context = nullcontext() if render else patch.object(rc.robosuite, "make", no_cameras)
    with context:
        env, _ = rc.create_robocasa_env(cfg, seed=seed, episode_idx=episode)
    try:
        env.reset()
        text = env.get_ep_meta()["lang"]
        for _ in range(10):
            obs, _, _, _ = env.step(np.zeros(env.action_spec[0].shape))
        initially_solved = bool(env._check_success())
        return env, obs, text, initially_solved
    except BaseException:
        env.close()
        raise


def replay_start(rc, cfg, meta, prefix, render):
    env, _, text, initially_solved = reset(rc, cfg, meta["seed"], meta["episode"], render=render)
    try:
        if initially_solved or text != meta["text"]:
            raise RuntimeError("Counterfactual reset differs from the recorded task")
        for a in prefix:
            env.step(a)
            env._check_success()
        return env
    except BaseException:
        env.close()
        raise


def physical_paths(rc, cfg, meta, state, prefix, actions, finalists):
    paths = {}
    render = False
    for candidate in finalists:
        env = replay_start(rc, cfg, meta, prefix, render=render)
        try:
            # Disabling cameras can change floating-point roundoff in contact
            # updates. Fall back to the recording configuration if it diverges.
            observed = env.sim.get_state().flatten()
            if not render and not np.allclose(observed, state, rtol=0, atol=REPLAY_STATE_ATOL):
                env.close()
                env = None
                render = True
                env = replay_start(rc, cfg, meta, prefix, render=render)
                observed = env.sim.get_state().flatten()
            np.testing.assert_allclose(
                observed,
                state,
                rtol=0,
                atol=REPLAY_STATE_ATOL,
                err_msg=f"Could not replay {meta['task']} chunk {meta['chunk']}",
            )
            (site,) = env.robots[0].eef_site_id.values()
            xyz = []
            for a in actions[candidate, : cfg.num_open_loop_steps]:
                env.step(padded(env, a))
                env._check_success()
                xyz.append(env.sim.data.site_xpos[site].copy() * 1000)
            paths[candidate] = np.asarray(xyz)
        finally:
            if env is not None:
                env.close()
    return paths
