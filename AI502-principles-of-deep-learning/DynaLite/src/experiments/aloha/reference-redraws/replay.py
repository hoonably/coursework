"""Replay DynaLite's recorded ALOHA panel through the unmodified Cosmos server."""

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import sys
from time import perf_counter
from unittest.mock import patch

from gpu import reserve
from schedules import CONTROLS, MODES, PLANS, REDRAWS, budget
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
            name: sha(HERE / name) for name in ("replay.py", "stage_timing.py", "schedules.py")
        },
        flags=flags,
        data_revision=DATA_REV,
        scenes=jobs,
        schedules={mode: dict(PLANS[mode], expected_calls=budget(mode)) for mode in MODES},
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


def main():
    import numpy as np
    from cosmos_policy.experiments.robot import cosmos_utils
    from kinematics import AlohaKinematics
    from uai_cache import register_configs_offline

    parser = argparse.ArgumentParser(
        description="Replay fixed ALOHA proposals with four scoring-noise redraws."
    )
    parser.add_argument("--host", choices=("juyu", "uai"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runs = HERE.parent
    data, manifest, source_cfg = prepare(runs, args.host)
    deploy = importlib.import_module("cosmos_policy.experiments.robot.aloha.deploy")
    cfg = planner_config(deploy, manifest["flags"])
    fk = AlohaKinematics(Path(source_cfg["robot_xml"]))
    with ExitStack() as locks:
        reserve(locks, args.host)
        deploy.set_seed_everywhere(cfg.seed)
        deploy.mp.set_start_method("spawn", force=True)
        cfg.replay_mode_index = deploy.mp.Value("i", 0)
        with (
            register_configs_offline(),
            patch.object(cosmos_utils, "persistent_parallel_worker", profiled_worker),
        ):
            server = deploy.PolicyServer(cfg)
        locks.callback(server.worker_pool.shutdown)
        for scene in manifest["scenes"]:
            target = output / f"{scene['index']:04}.json"
            if target.exists():
                continue
            observation = observe(data, scene)
            decisions = {}
            for name in ("official", *CONTROLS):
                cfg.replay_mode_index.value = MODES.index(name)
                decisions[name] = decide(deploy, server, dict(observation), name)
            official = decisions["official"]
            ref = fk(official["candidate_actions"])[official["winner"]]

            def compare(name):
                item = decisions[name]
                if not np.array_equal(official["candidate_actions"], item["candidate_actions"]):
                    raise ValueError(f"Redraw changed the action proposals: {name}")
                path = fk(item["candidate_actions"])[item["winner"]]
                return [item["winner"], float(np.linalg.norm(path - ref, axis=-1).mean())]

            redraws = [compare(name) for name in REDRAWS]
            tolerance = max(float(np.mean([gap for _, gap in redraws])), compare("fine")[1])
            write(
                target,
                dict(
                    index=scene["index"],
                    split=scene["split"],
                    reference=official["winner"],
                    redraws=redraws,
                    tolerance_mm=tolerance,
                ),
            )


if __name__ == "__main__":
    main()
