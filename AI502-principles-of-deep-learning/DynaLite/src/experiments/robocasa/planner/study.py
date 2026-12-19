"""Calibrate each ALOHA-style sampler on RoboCasa, then measure paired task success."""

from dataclasses import replace
from statistics import mean
from time import perf_counter

import numpy as np
import rc_sim
from design import NATIVE, choices
from paths import PathSnapshot
from protocol import ACTION_REDRAWS, CALIBRATION, EVALUATION, load, save
from select_single import cached, winners


def configure(checkpoint):
    from cosmos_policy.experiments.robot.robocasa import run_robocasa_eval as rc

    cfg = rc.PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
        ckpt_path=str(checkpoint / "Cosmos-Policy-RoboCasa-Predict2-2B.pt"),
        dataset_stats_path=str(checkpoint / "robocasa_dataset_statistics.json"),
        t5_text_embeddings_path=str(checkpoint / "robocasa_t5_embeddings.pkl"),
        num_queries_best_of_n=4,
        use_parallel_inference=True,
        available_gpus="0,1,2,3",
        ar_future_prediction=True,
        ar_value_prediction=True,
        ar_qvalue_prediction=False,
        num_denoising_steps_action=5,
        num_denoising_steps_future_state=5,
        num_denoising_steps_value=5,
        use_ensemble_future_state_predictions=True,
        use_ensemble_value_predictions=True,
        num_future_state_predictions_in_ensemble=3,
        num_value_predictions_in_ensemble=5,
        value_ensemble_aggregation_scheme="majority_mean",
        parallel_timeout=120,
    )
    rc.validate_config(cfg)
    if not set(CALIBRATION + EVALUATION) <= set(rc.TASK_MAX_STEPS):
        raise RuntimeError("Task unavailable in official evaluator")
    return rc, cfg


def reset(rc, cfg, episode, calibration):
    root = 10_000_003 if calibration else 2_000_003
    for attempt in range(16):
        seed = root + 195 * 256 * (episode + 50 * attempt)
        env, observation, text, solved = rc_sim.reset(rc, cfg, seed, episode, render=True)
        if not solved:
            info = dict(seed=seed, reset_attempt=attempt, fingerprint=rc_sim.fingerprint(env))
            return env, observation, text, info
        env.close()
    raise RuntimeError(f"No unsolved start for {cfg.task_name} at {episode}")


def advance(env, actions, limit):
    raw = None
    for i, cmd in enumerate(actions[:limit]):
        raw, _, _, _ = env.step(rc_sim.padded(env, cmd))
        if env._check_success():
            return raw, i + 1, True
    return raw, min(len(actions), limit), False


def delta(path, ref):
    return float(np.linalg.norm(path - ref, axis=-1).mean())


def snapshot_case(rc, cfg, planner, case):
    task, episode, target = case
    env, raw, text, info = reset(rc, replace(cfg, task_name=task), episode, calibration=True)
    try:
        for chunk in range(target + 1):
            obs = rc.prepare_observation(raw, cfg.flip_images)
            snap = PathSnapshot(env)
            if chunk == target:
                break
            output = planner.query(obs, text, NATIVE)
            raw, _, done = advance(env, output["actions"][output["winner"]], 16)
            if done:
                snap.restore()
                break
        return env, obs, text, snap, info | {"chunk": chunk, "task": task, "episode": episode}
    except BaseException:
        env.close()
        raise


def calibration_case(rc, cfg, planner, root, idx, case):
    dest = root / "calibration" / f"{idx:02d}.json"
    if dest.exists():
        return load(dest)
    start = perf_counter()
    env, obs, text, snap, info = snapshot_case(rc, cfg, planner, case)
    try:
        actual = planner.query(obs, text, NATIVE, cache=True)
        refs = [snap.path(candidate) for candidate in actual["actions"]]
        winner = actual["winner"]
        gaps = [delta(path, refs[winner]) for path in refs]
        action_gaps = {str(m): [] for m in choices(NATIVE["action"][0])}
        action_tau = []
        for lane, worker in enumerate(actual["workers"]):
            distances = [
                delta(snap.path(np.asarray(action)), refs[lane])
                for action in worker["action_references"]
            ]
            action_tau.append(max(mean(distances[:-1]), distances[-1]))
            for mask, action in worker["action_variants"].items():
                action_gaps[str(mask)].append(delta(snap.path(np.asarray(action)), refs[lane]))
        redraws = [
            gaps[planner.query(obs, text, NATIVE, rescore_offset=seed)["winner"]]
            for seed in ACTION_REDRAWS[:4]
        ]
        fine = gaps[planner.query(obs, text, NATIVE, fine=True)["winner"]]
        row = dict(
            index=idx,
            **info,
            text=text,
            official_scores=actual["scores"],
            official_winner=winner,
            gaps_mm=gaps,
            tau_mm=max(mean(redraws), fine),
            action_tau=action_tau,
            action_gaps=action_gaps,
            workers=[{k: w[k] for k in ("future_scores", "value_scores")} for w in actual["workers"]],
            elapsed_seconds=perf_counter() - start,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.with_suffix(".npz.part")
        with staging.open("wb") as stream:
            np.savez_compressed(
                stream,
                **obs,
                paths_mm=np.asarray(refs),
                actions=actual["actions"],
                values=actual["scores"],
            )
        staging.replace(dest.with_suffix(".npz"))
        save(dest, row)
        return load(dest)
    finally:
        env.close()


def validate_native(rc, cfg, planner, root, local_rows, provisional):
    checked = []
    for row in local_rows:
        path = root / "validation" / f"{row['index']:02d}.json"
        if not path.exists():
            with np.load(root / "calibration" / f"{row['index']:02d}.npz", allow_pickle=False) as data:
                obs = {
                    key: data[key]
                    for key in ("primary_image", "secondary_image", "wrist_image", "proprio")
                }
                ref_actions = data["actions"]
            decisions = {}
            for stage in ("future", "value"):
                plan = NATIVE | {stage: provisional["single_stages"][stage]}
                actual = planner.query(obs, row["text"], plan)
                approximation, _ = winners(
                    np.asarray([cached(row, stage, plan[stage])], dtype=np.float32)
                )
                np.testing.assert_allclose(actual["scores"], approximation[0], atol=1e-6, rtol=0)
                np.testing.assert_array_equal(actual["actions"], ref_actions)
                decisions[stage] = int(row["gaps_mm"][actual["winner"]] > row["tau_mm"])
            save(path, decisions)
        checked.append(load(path))
    return {stage: sum(row[stage] for row in checked) for stage in ("future", "value")}


def run_trial(rc, cfg, planner, directory, mode, plan, task, episode):
    cached_path = directory / "evaluation" / f"{task}-{episode:02d}" / f"{mode}.json"
    if cached_path.exists():
        return load(cached_path)
    cfg = replace(cfg, task_name=task)
    start = perf_counter()
    env, raw, text, initial = reset(rc, cfg, episode, calibration=False)
    try:
        steps_count, success = 0, False
        decisions = []
        limit = rc.TASK_MAX_STEPS[task]
        while steps_count < limit:
            obs = rc.prepare_observation(raw, cfg.flip_images)
            r = planner.query(obs, text, plan)
            path = r["actions"][r["winner"]]
            raw, count, success = advance(env, path, limit - steps_count)
            steps_count += count
            decisions.append(
                dict(
                    seconds=r["seconds"],
                    calls=r["calls"],
                    winner=r["winner"],
                    values=r["scores"],
                    executed_actions=path[:count].tolist(),
                    stages=[worker["stages"] for worker in r["workers"]],
                )
            )
            if success:
                break
        row = dict(
            task=task,
            episode=episode,
            mode=mode,
            success=bool(success),
            steps=steps_count,
            **initial,
            elapsed_seconds=perf_counter() - start,
            latency=[decision["seconds"] for decision in decisions],
        )
        row["decisions"] = decisions
        save(cached_path, row)
        return row
    finally:
        env.close()
