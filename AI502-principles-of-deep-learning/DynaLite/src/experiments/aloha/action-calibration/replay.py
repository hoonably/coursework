"""Replay DynaLite's recorded ALOHA panel through the unmodified Cosmos server."""

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import fcntl
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
from time import perf_counter, sleep, time
from unittest.mock import patch

from gpu import reserve
from calibration import calibration_pool
from schedules import BY_BUDGET, GRIDS, INDEX, REDRAWS, STAGES, budget, depth
from uai_cache import register_configs_offline
from stage_timing import profiled_worker


HERE = Path(__file__).resolve().parent
GPU_IDS = (0, 1, 2, 3)
PHYSICAL = {"juyu": GPU_IDS, "uai": (2, 3, 4, 5)}
PINNED_CODE = {
    "aloha/deploy.py": "08b0d7e33b6510647ce80b2224060ed0916336fc2273a2a0f4df3989e49d039c",
    "cosmos_utils.py": "a95c74f33f519f4c0ce048c3ba2694989d3a7c431bf0f324a274413cde4c0b47",
}
OFFICIAL_DEPLOY = "cosmos_policy/experiments/robot/aloha/deploy.py"
OFFICIAL_WORKER = "cosmos_policy/experiments/robot/cosmos_utils.py"
QUERY_TIME = re.compile(r"Parallel queries completed: (\d+) results in ([0-9.]+)s")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upstream_flags(deploy_file):
    source = deploy_file.read_text()
    section = source.split("(main planning config)", 1)[1].split("# Same as above", 1)[0]
    words = shlex.split(
        " ".join(
            line.strip().removesuffix("\\")
            for line in section.splitlines()
            if line.strip().startswith("--")
        )
    )
    if any(not key.startswith("--") for key in words[::2]) or len(words) % 2:
        raise ValueError("Expected the official ALOHA example's flag/value pairs")
    official = dict(zip(words[::2], words[1::2]))
    if official["--num_queries_best_of_n"] != "8":
        raise ValueError("The upstream ALOHA best-of-eight example has changed")
    return official


def prepare(runs, host):
    from observations import DATA_REV, MODEL_REVISIONS, VENDOR_REV

    inputs = runs / "aloha-inputs"
    cache = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache/huggingface/hub")))
    source_cfg = {"cache": str(cache), "robot_xml": os.environ["PAPER_ROBOT_XML"]}
    vendor = Path(os.environ["COSMOS_POLICY_ROOT"])
    for name, expected in PINNED_CODE.items():
        if sha(vendor / "cosmos_policy/experiments/robot" / name) != expected:
            raise ValueError(f"Pinned upstream code differs for {name}")
    sys.path.insert(0, str(vendor))
    assets = {}
    for role, (repo, rev) in MODEL_REVISIONS.items():
        root = cache / f"models--nvidia--{repo}" / "snapshots" / rev
        assets[role] = dict(
            checkpoint=root / f"{repo}.pt",
            statistics=root / "aloha_dataset_statistics.json",
            embeddings=root / "aloha_t5_embeddings.pkl",
        )
        if not all(path.is_file() for path in assets[role].values()):
            raise ValueError(f"Missing pinned model assets for {role}")
    assets["vendor_commit"] = VENDOR_REV
    flags = upstream_flags(vendor / OFFICIAL_DEPLOY)
    revisions = {
        "--ckpt_path": assets["base"]["checkpoint"],
        "--planning_model_ckpt_path": assets["planner"]["checkpoint"],
        "--dataset_stats_path": assets["base"]["statistics"],
        "--t5_text_embeddings_path": assets["base"]["embeddings"],
    }
    for key, local in revisions.items():
        org, repo, *_ = flags[key].split("/")
        if f"models--{org}--{repo}" not in Path(local).parts:
            raise ValueError(f"The cache entry differs from the released model for {key}")
    flags.update({key: str(path) for key, path in revisions.items()})
    flags["--num_queries_best_of_n"] = str(len(GPU_IDS))
    flags["--available_gpus"] = ",".join(map(str, GPU_IDS))
    data = cache / "datasets--nvidia--ALOHA-Cosmos-Policy" / "snapshots" / DATA_REV
    jobs = read(inputs / "cohort.json")
    if Counter(scene["split"] for scene in jobs) != {"cal": 20, "test": 165}:
        raise ValueError("Expected the frozen 20/165 ALOHA replay split")
    if len({scene["index"] for scene in jobs}) != 185:
        raise ValueError("Duplicate ALOHA scenes")
    for scene in jobs:
        if not (data / scene["job"][0]).is_file():
            raise FileNotFoundError(data / scene["job"][0])
    manifest = dict(
        upstream_commit=assets["vendor_commit"],
        backend_hashes={name: sha(vendor / name) for name in (OFFICIAL_DEPLOY, OFFICIAL_WORKER)},
        harness_hashes={
            name: sha(HERE / name)
            for name in (
                "replay.py",
                "stage_timing.py",
                "schedules.py",
                "uai_cache.py",
                "reference.json",
                "analysis.py",
                "coordinate.py",
            )
        },
        flags=flags,
        data_revision=DATA_REV,
        scenes=jobs,
        action_grid_indices={n: list(v) for n, v in GRIDS.items()},
        redraw_offsets=REDRAWS,
        paper_rule=dict(alpha=0.1, delta=0.05, refinement_calls=50, unit="scene-and-candidate-noise"),
    )
    os.chdir(vendor)
    return data, manifest, source_cfg


def planner_config(deploy, flags):
    argv = [word for pair in flags.items() for word in pair]
    cfg = deploy.draccus.parse(deploy.DeployConfig, args=argv)
    deploy.validate_config(cfg)
    if (
        not (
            cfg.use_parallel_inference
            and cfg.ar_future_prediction
            and cfg.ar_value_prediction
            and cfg.use_ensemble_future_state_predictions
            and cfg.use_ensemble_value_predictions
        )
        or (
            cfg.num_queries_best_of_n,
            cfg.num_future_state_predictions_in_ensemble,
            cfg.num_value_predictions_in_ensemble,
            cfg.seed,
        )
        != (4, 3, 5, 195)
        or cfg.value_ensemble_aggregation_scheme != "majority_mean"
    ):
        raise ValueError("The recorded configuration is not the intended upstream ALOHA planner")
    return cfg


def observe(data, scene):
    from observations import read_observation

    episode, task, position, frame, _ = scene["job"]
    item = read_observation((data / episode, task, position), data)
    if item["frame"] != frame:
        raise ValueError(f"Unexpected frame for {episode}")
    return dict(item["observation"], task_description=item["instruction"], return_all_query_results=True)


def decide(deploy, server, observation, mode):
    import numpy as np

    points = {}
    official_query = deploy.query_model_parallel
    official_response = deploy.JSONResponse

    def query(*args, **kwargs):
        points["query_start"] = perf_counter()
        rows = official_query(*args, **kwargs)
        points["query_end"] = perf_counter()
        points["workers"] = [row["stage_timing"] for row in rows]
        return rows

    def response_wrapper(*args, **kwargs):
        points["decision_end"] = perf_counter()
        return official_response(*args, **kwargs)

    log = io.StringIO()
    with (
        redirect_stdout(log),
        patch.object(deploy, "query_model_parallel", query),
        patch.object(deploy, "JSONResponse", response_wrapper),
    ):
        start = perf_counter()
        response = server.get_server_action(observation)
        end = perf_counter()
    message = log.getvalue()
    match = QUERY_TIME.search(message)
    if match is None or int(match.group(1)) != len(GPU_IDS) or response == "error":
        raise RuntimeError(f"The upstream server did not return four parallel queries\n{message}")
    result = deploy.json_numpy.loads(response.body)
    scores = np.asarray(result["all_value_predictions"], dtype=float)
    actions = np.asarray(result["all_actions"])
    if (
        scores.shape != (4,)
        or actions.shape != (4, 50, 14)
        or not (np.isfinite(scores).all() and np.isfinite(actions).all())
    ):
        raise ValueError("Invalid upstream action or score shape")
    winner = int(scores.argmax())
    if not np.array_equal(actions[winner], result["actions"]):
        raise ValueError("Returned action disagrees with the upstream score ranking")
    workers = points["workers"]
    if [(row["gpu"], row["seed"], row["mode"]) for row in workers] != [
        (i, server.cfg.seed + i, mode) for i in GPU_IDS
    ]:
        raise ValueError(f"GPU timings do not match the four {mode} candidates")
    clock = dict(
        decision_seconds=points["decision_end"] - start,
        preprocess_seconds=points["query_start"] - start,
        parallel_query_seconds=points["query_end"] - points["query_start"],
        final_selection_seconds=points["decision_end"] - points["query_end"],
        response_serialization_seconds=end - points["decision_end"],
        handler_seconds=end - start,
    )
    return dict(
        timing=clock,
        workers=workers,
        winner=winner,
        seed=server.cfg.seed + winner,
        scores=scores.tolist(),
        selected_action=actions[winner].tolist(),
        candidates_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
        candidate_actions=actions,
    )


def measured_calls(result):
    return sum(
        worker["stages"][name]["denoiser_calls"] for worker in result["workers"] for name in STAGES
    )


def timing_fields(result):
    # Use one actual worker per scene so its stage breakdown is internally consistent.
    worker = max(
        result["workers"], key=lambda w: sum(w["stages"][name]["wall_seconds"] for name in STAGES)
    )
    fields = dict(result["timing"])
    for stage, spans in worker["stages"].items():
        fields.update(
            {f"{stage}_{key}": value for key, value in spans.items() if key.endswith("_seconds")}
        )
    fields["slowest_worker_wall_seconds"] = sum(
        worker["stages"][name]["wall_seconds"] for name in STAGES
    )
    fields["parallel_overhead_seconds"] = (
        fields["parallel_query_seconds"] - fields["slowest_worker_wall_seconds"]
    )
    return fields


def distances(paths, reference):
    import numpy as np

    return np.linalg.norm(paths - reference, axis=-1).mean(axis=(-2, -1))


def generate(deploy, server, observation, name):
    import numpy as np

    server.cfg.generator_only.value = True
    server.cfg.replay_mode_index.value = INDEX[name]
    obs = dict(observation)
    for key in ("primary_image", "left_wrist_image", "right_wrist_image"):
        obs[key] = np.asarray(obs[key], dtype=np.uint8)
    obs["proprio"] = np.asarray(obs["proprio"], dtype=np.float32)
    start = perf_counter()
    rows = deploy.query_model_parallel(server.cfg, obs, obs["task_description"], server.worker_pool)
    elapsed = perf_counter() - start
    actions = np.asarray([r["actions"] for r in rows])
    if actions.shape != (4, 50, 14) or not np.isfinite(actions).all():
        raise ValueError((name, actions.shape))
    for gpu, row in enumerate(rows):
        w = row["stage_timing"]
        if (w["gpu"], w["seed"], w["mode"]) != (gpu, 195 + gpu, name):
            raise ValueError("Mismatched action worker")
        span = w["stages"]["action"]
        if span["denoiser_calls"] != depth(name) or min(span["wall_seconds"], span["cuda_seconds"]) <= 0:
            raise ValueError("Action hook or timer mismatch")
    return actions, elapsed


def planner(deploy, server, obs, name):
    server.cfg.generator_only.value = False
    server.cfg.replay_mode_index.value = INDEX[name]
    r = decide(deploy, server, dict(obs), name)
    if measured_calls(r) != budget(name):
        raise RuntimeError("Planner calls disagree with observed forwards")
    return r


def pack(path, **values):
    import numpy as np

    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **values)
    tmp.replace(path)


def fingerprint(actions):
    import numpy as np

    return hashlib.sha256(np.asarray(actions, dtype="<f8").tobytes()).hexdigest()


def smoke(deploy, server, obs, fk, scene, historical):
    import numpy as np

    out = {}
    names = (
        "official",
        "grid_0123456789",
        "grid_0",
        "grid_02",
        "grid_09",
        "grid_017",
        "even_3",
        "fine50",
        *REDRAWS,
    )
    generated = {}
    for n in names:
        a, t = generate(deploy, server, obs, n)
        generated[n] = a
        out[n] = dict(action_hash=fingerprint(a), action_calls_per_gpu=depth(n), seconds=t)
    if not np.array_equal(generated["official"], generated["grid_0123456789"]):
        raise ValueError("Full grid regression")
    if np.array_equal(generated["grid_02"], generated["grid_09"]):
        raise ValueError("Distinct two-call locations collapsed")
    if len({out[n]["action_hash"] for n in (*REDRAWS, "official")}) != 9:
        raise ValueError("Noise redraw duplicated")
    for n in ("official", "grid_02", "grid_017", "even_3"):
        r = planner(deploy, server, obs, n)
        if not np.array_equal(r["candidate_actions"], generated[n]):
            raise ValueError("Action generator differs from the planner")
        out[n].update(
            winner=r["winner"],
            scores=r["scores"],
            decision_seconds=r["timing"]["decision_seconds"],
            actual_total_calls=measured_calls(r),
        )
        if n == "official" and (
            r["candidates_sha256"] != historical["hash"]
            or r["scores"] != historical["scores"]
            or r["winner"] != historical["winner"]
        ):
            raise ValueError("Released planner did not reproduce frozen reference")
    base = fk(generated["official"])
    tau = np.maximum(
        np.mean([distances(fk(generated[n]), base) for n in REDRAWS], axis=0),
        distances(fk(generated["fine50"]), base),
    )
    if tau.shape != (4,) or not np.isfinite(tau).all():
        raise ValueError("Invalid tolerance")
    return dict(scene=scene["index"], task=scene["job"][1], tolerances_mm=tau.tolist(), checks=out)


def waitfile(path):
    deadline = time() + 6 * 3600
    while not path.exists():
        if time() > deadline:
            raise TimeoutError(path)
        sleep(2)
    return read(path)


def replica(stack, slot, flags, hook, request=None):
    """Use separate processes for deployment hooks, request paths and seed state."""
    deploy = importlib.import_module("cosmos_policy.experiments.robot.aloha.deploy")
    from cosmos_policy.experiments.robot import cosmos_utils

    cfg = planner_config(deploy, flags)
    cfg.parallel_timeout = 900
    deploy.set_seed_everywhere(cfg.seed)
    if request is not None:
        cfg.single_request = str(request)
    else:
        cfg.generator_only = deploy.mp.Value("b", False)
        cfg.replay_mode_index = deploy.mp.Value("i", 0)
    with register_configs_offline(), patch.object(cosmos_utils, "persistent_parallel_worker", hook):
        server = deploy.PolicyServer(cfg)
    stack.callback(server.worker_pool.shutdown)
    if not server.worker_pool.initialized or set(server.worker_pool.workers) != set(GPU_IDS):
        raise RuntimeError(f"Invalid planner in slot {slot}")
    return deploy, server


def budget_job(deploy, server, data, fk, job):
    import numpy as np

    target, scene, base, names = job
    obs = observe(data, scene)
    actions = []
    gaps = []
    seconds = []
    for n in names:
        a, t = generate(deploy, server, obs, n)
        actions.append(a)
        gaps.append(distances(fk(a), base))
        seconds.append(t)
    pack(
        target,
        names=np.array(names),
        actions=np.asarray(actions),
        gaps_mm=np.array(gaps),
        seconds=seconds,
    )


def action_replica(stack, slot, flags, data, xml):
    from kinematics import AlohaKinematics

    deploy, server = replica(stack, slot, flags, profiled_worker)
    fk = AlohaKinematics(Path(xml))
    return lambda job: budget_job(deploy, server, data, fk, job)


def simulate(args, data, manifest, source_cfg):
    import numpy as np

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    for folder in ("references", "calibration", "evaluation"):
        (out / folder).mkdir(exist_ok=True)
    history = read(HERE / "reference.json")

    def status(state, **info):
        write(
            out / "status.json",
            dict(state=state, pid=os.getpid(), host=args.host, updated=time(), **info),
        )

    with ExitStack() as locks:
        guard = locks.enter_context((out / "run.lock").open("a"))
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads(json.dumps(manifest))
        saved = out / "manifest.json"
        if saved.exists() and read(saved) != manifest:
            raise ValueError("Frozen run changed")
        write(saved, manifest)
        if (out / "finished.json").exists():
            return
        try:
            reserve(locks, args.host)
            deploy = importlib.import_module("cosmos_policy.experiments.robot.aloha.deploy")
            from cosmos_policy.experiments.robot import cosmos_utils
            from kinematics import AlohaKinematics

            fk = AlohaKinematics(Path(source_cfg["robot_xml"]))
            cfg = planner_config(deploy, manifest["flags"])
            os.environ["DETERMINISTIC"] = "True"
            deploy.set_seed_everywhere(cfg.seed)
            deploy.mp.set_start_method("spawn", force=True)
            cfg.parallel_timeout = 900
            cfg.generator_only = deploy.mp.Value("b", False)
            cfg.replay_mode_index = deploy.mp.Value("i", 0)
            status("loading_models")
            with (
                register_configs_offline(),
                patch.object(cosmos_utils, "persistent_parallel_worker", profiled_worker),
            ):
                server = deploy.PolicyServer(cfg)
            pool = server.worker_pool
            if pool is None or not pool.initialized or set(pool.workers) != set(GPU_IDS):
                raise RuntimeError("Invalid GPU team")
            locks.callback(pool.shutdown)

            def reference(scene, obs):
                path = out / "references" / f"{scene['index']:04}.npz"
                if not path.exists():
                    all_actions = {
                        n: generate(deploy, server, obs, n)[0] for n in ("official", *REDRAWS, "fine50")
                    }
                    a = all_actions["official"]
                    ref = history[str(scene["index"])]
                    if ref["hash"] not in {
                        hashlib.sha256(a.astype(dtype).tobytes()).hexdigest()
                        for dtype in ("float32", "float64")
                    }:
                        raise RuntimeError(f"Official actions mismatch at {scene['index']}")
                    base = fk(a)
                    noise = np.mean([distances(fk(all_actions[n]), base) for n in REDRAWS], axis=0)
                    fine = distances(fk(all_actions["fine50"]), base)
                    pack(
                        path,
                        base=base,
                        tau=np.maximum(noise, fine),
                        noise_mm=noise,
                        fine_mm=fine,
                        **all_actions,
                    )
                with np.load(path) as z:
                    return z["base"], z["tau"], z["official"]

            cal = [s for s in manifest["scenes"] if s["split"] == "cal"]
            test = [s for s in manifest["scenes"] if s["split"] == "test"]
            host_index = 0 if args.host == "juyu" else 1
            status("smoke", scene=cal[0]["index"])
            write(
                out / "smoke.json",
                smoke(deploy, server, observe(data, cal[0]), fk, cal[0], history[str(cal[0]["index"])]),
            )
            status("waiting_for_smoke_gate")
            waitfile(out / "go.json")
            mycal = cal[host_index::2]
            panel = []
            for ix, scene in enumerate(mycal):
                status("calibration_references", completed=ix, of=len(mycal))
                obs = observe(data, scene)
                ref, tau, _ = reference(scene, obs)
                panel.append((scene, obs, ref, tau))
            main_job = lambda job: budget_job(deploy, server, data, fk, job)
            with calibration_pool(
                main_job, action_replica, manifest["flags"], data, source_cfg["robot_xml"]
            ) as dispatch:
                for count in range(1, 11):
                    names = BY_BUDGET[count]
                    folder = out / "calibration" / f"n{count:02}"
                    folder.mkdir(exist_ok=True)
                    tasks = [
                        (folder / f"{scene['index']:04}.npz", scene, ref, names)
                        for scene, _, ref, _ in panel
                    ]
                    status("calibration", budget=count, placements=len(names))
                    dispatch(job for job in tasks if not job[0].exists())
                    rows = []
                    for scene, obs, base, tau in panel:
                        target = folder / f"{scene['index']:04}.npz"
                        with np.load(target) as z:
                            if tuple(z["names"]) != names or z["gaps_mm"].shape != (len(names), 4):
                                raise ValueError("Incomplete budget")
                            rows.append(
                                dict(
                                    index=scene["index"],
                                    task=scene["job"][1],
                                    tau=tau.tolist(),
                                    gaps=z["gaps_mm"].tolist(),
                                    seconds=z["seconds"].tolist(),
                                )
                            )
                    write(
                        out / f"round_{count:02}.json", dict(budget=count, names=list(names), rows=rows)
                    )
                    status("waiting_for_budget_decision", budget=count)
                    command = waitfile(out / f"decision_{count:02}.json")
                    if command["stop"]:
                        break
            if not command["stop"]:
                raise RuntimeError("No decision by the released budget")
            selected = command["selected"]
            uniform = "even_" + str(depth(selected))
            names = list(dict.fromkeys(("official", selected, uniform)))
            test = test[host_index::2]
            for ix, scene in enumerate(test):
                path = out / "evaluation" / f"{scene['index']:04}.json"
                if path.exists():
                    continue
                status("evaluation", scene=scene["index"], completed=ix, of=len(test), selected=selected)
                obs = observe(data, scene)
                base, tau, official_actions = reference(scene, obs)
                records = {}
                # Balance which arm is timed first on both hosts.
                order = names[ix % len(names) :] + names[: ix % len(names)]
                if ix // len(names) % 2:
                    order = order[::-1]
                for n in order:
                    r = planner(deploy, server, obs, n)
                    paths = fk(r["candidate_actions"])
                    gaps = distances(paths, base)
                    records[n] = dict(
                        winner=r["winner"],
                        scores=r["scores"],
                        hash=r["candidates_sha256"],
                        candidate_mm=gaps.tolist(),
                        candidate_exceed=(gaps > tau).tolist(),
                        timing=timing_fields(r),
                        actual_calls=measured_calls(r),
                        workers=r["workers"],
                        selected_path=paths[r["winner"]],
                    )
                    if n == "official":
                        h = history[str(scene["index"])]
                        if (
                            not np.array_equal(official_actions, r["candidate_actions"])
                            or r["scores"] != h["scores"]
                            or r["winner"] != h["winner"]
                        ):
                            raise ValueError("Held-out reference mismatch")
                winner_ref = records["official"]["selected_path"]
                for r in records.values():
                    r["winning_gap_mm"] = float(distances(r.pop("selected_path"), winner_ref))
                write(
                    path,
                    dict(
                        index=scene["index"],
                        task=scene["job"][1],
                        order=order,
                        tau=tau.tolist(),
                        modes=records,
                    ),
                )
            write(out / "finished.json", dict(scenes=len(test), selected=selected, uniform=uniform))
            status("complete", scenes=len(test))
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--host", choices=tuple(PHYSICAL), required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    data, manifest, source_cfg = prepare(args.runs.resolve(), args.host)
    if args.command == "preflight":
        from kinematics import AlohaKinematics

        AlohaKinematics(Path(source_cfg["robot_xml"]))
        observe(data, next(scene for scene in manifest["scenes"] if scene["split"] == "cal"))
        print(f"Verified pinned ALOHA assets and {len(manifest['scenes'])} recorded scenes")
    else:
        simulate(args, data, manifest, source_cfg)
