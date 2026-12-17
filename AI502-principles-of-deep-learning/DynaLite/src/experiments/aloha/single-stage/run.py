"""Run the paired ALOHA single-stage calibration and held-out trace collection."""

import argparse
import fcntl
import hashlib
import importlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import shutil
import sys
from time import perf_counter, time
from unittest.mock import patch

from design import ACTION, NATIVE, STAGES, total, validate
from worker import run_worker

ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent
PREVIOUS = RUNS / "aloha-action"
sys.path.insert(1, str(PREVIOUS))

import replay as base
from calibration import calibration_pool
from uai_cache import register_configs_offline

SMOKE_PLANS = {
    "official": NATIVE,
    "action-only": ACTION,
    "future-only": {**NATIVE, "future": (1, 5, 9)},
    "value-only": {**NATIVE, "value": (1, 1, 3, 5, 9) * 3},
}


def action_paths(fk, result):
    return fk(result["candidate_actions"])


def equal(result, reference):
    return (
        result["scores"] == reference["scores"]
        and result["winner"] == reference["winner"]
        and result["candidates_sha256"] == reference["candidates_sha256"]
    )


def verify_historical(result, reference):
    if not equal(result, {**reference, "candidates_sha256": reference["hash"]}):
        raise RuntimeError("Released Best-of-4 output changed")


def inspect_trace(result, max_items=2):
    import numpy as np

    for k, worker in enumerate(result["workers"]):
        trace = worker["trace"]
        path = Path(trace["path"])
        if (
            not path.is_file()
            or path.stat().st_size != trace["bytes"]
            or trace["count"] != worker["actual_network_forwards"]
        ):
            raise ValueError(f"Trace missing on GPU {k}")
        if max_items and k < max_items:
            with np.load(path, allow_pickle=False) as saved:
                expected = [
                    (s, d["draw"], i)
                    for s in STAGES
                    for d in worker["draws"][s]
                    for i in range(d["denoiser_calls"])
                ]
                assert list(zip(saved["stage"], saved["draw"], saved["call"])) == expected
                x, x0, sigma = saved["x_sigma"], saved["x0_pred"], saved["sigma"].reshape(-1)
                if (
                    len(x) != len(expected)
                    or x.shape != x0.shape
                    or len(sigma) != len(x)
                    or not np.isfinite(x).all()
                    or not np.isfinite(x0).all()
                    or not (sigma > 0).all()
                ):
                    raise ValueError(f"Invalid EDM trace on GPU {k}")
                for i in range(1, len(expected)):
                    if expected[i][2] and not sigma[i] < sigma[i - 1]:
                        raise ValueError("Non-decreasing sigma within draw")


def collect(scene, folder, data, fk, execute, refs):
    path = folder / f"{scene['index']:04}.json"
    if path.exists():
        return base.read(path)
    begin = perf_counter()
    obs = base.observe(data, scene)
    r = execute(obs, "official", NATIVE, cache=True)
    reference = refs[str(scene["index"])]
    verify_historical(r, reference)
    paths = action_paths(fk, r)
    gaps = base.distances(paths, paths[r["winner"]])
    row = dict(
        index=scene["index"],
        task=scene["job"][1],
        official_scores=r["scores"],
        official_winner=r["winner"],
        official_hash=r["candidates_sha256"],
        gaps_mm=gaps.tolist(),
        tau_mm=reference["tolerance_mm"],
        workers=r["workers"],
        collection_timing=r["timing"],
        wall_seconds=perf_counter() - begin,
    )
    base.write(path, row)
    return base.read(path)


def extra_planner(stack, slot, flags, data, xml, out):
    from kinematics import AlohaKinematics

    request = out / f"request-{slot}.json"
    deploy, server = base.replica(stack, slot, flags, run_worker, request)
    fk = AlohaKinematics(Path(xml))
    refs = base.read(PREVIOUS / "reference.json")

    def execute(obs, mode, plan, **kw):
        validate(plan)
        base.write(request, dict(mode=mode, plan=plan, **kw))
        return base.decide(deploy, server, dict(obs), mode)

    return lambda scene: collect(scene, out / "calibration", data, fk, execute, refs)


def run(args):
    import numpy as np

    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    for label in ("calibration", "native_validation", "evaluation", "traces"):
        (out / label).mkdir(exist_ok=True)

    def status(state, **fields):
        base.write(
            out / "status.json",
            dict(state=state, host=args.host, pid=os.getpid(), updated=time(), **fields),
        )

    with ExitStack() as locks:
        guard = locks.enter_context((out / "run.lock").open("a"))
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            data, manifest, source = base.prepare(RUNS, args.host)
            manifest["single_stage_sources"] = {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in ROOT.iterdir()
                if p.suffix in (".py", ".cpp", ".sh")
            }
            manifest["raw_trace_policy"] = (
                "All latent coordinates for actual denoiser calls, evaluation only"
            )
            manifest["trace_storage"] = "Float64 solver-space values per scene/mode/GPU"
            manifest = json.loads(json.dumps(manifest))
            previous = out / "manifest.json"
            if previous.exists() and base.read(previous) != manifest:
                raise ValueError(
                    "Run inputs changed. Keep completed output and use a new run directory."
                )
            refs = base.read(PREVIOUS / "reference.json")
            if len(refs) != 185 or shutil.disk_usage(out).free < 300 * 1024**3:
                raise ValueError("Missing references or less than 300 GiB free per server")
            if args.command == "preflight":
                print(
                    f"{args.host}: 185 frozen scenes, original model/code checksums, and trace storage verified"
                )
                return
            base.write(previous, manifest)
            if (out / "finished.json").exists():
                return
            base.reserve(locks, args.host)
            deploy = importlib.import_module("cosmos_policy.experiments.robot.aloha.deploy")
            from cosmos_policy.experiments.robot import cosmos_utils
            from kinematics import AlohaKinematics

            fk = AlohaKinematics(Path(source["robot_xml"]))
            cfg = base.planner_config(deploy, manifest["flags"])
            cfg.parallel_timeout = 900
            cfg.single_request = str(out / "request.json")
            os.environ["DETERMINISTIC"] = "True"
            deploy.set_seed_everywhere(cfg.seed)
            deploy.mp.set_start_method("spawn", force=True)
            status("loading_models")
            with (
                register_configs_offline(),
                patch.object(cosmos_utils, "persistent_parallel_worker", run_worker),
            ):
                server = deploy.PolicyServer(cfg)
            if (
                not server.worker_pool
                or not server.worker_pool.initialized
                or set(server.worker_pool.workers) != set(base.GPU_IDS)
            ):
                raise ValueError("Four upstream policy workers required")
            locks.callback(server.worker_pool.shutdown)
            cal = [s for s in manifest["scenes"] if s["split"] == "cal"]
            heldout = [s for s in manifest["scenes"] if s["split"] == "test"]
            shard = int(args.host == "uai")

            def execute(obs, mode, plan, **kw):
                validate(plan)
                base.write(Path(cfg.single_request), dict(mode=mode, plan=plan, **kw))
                result = base.decide(deploy, server, dict(obs), mode)
                if not kw.get("cache") and base.measured_calls(result) != total(plan):
                    raise ValueError("Global forwards disagree with requested schedule")
                return result

            def calibration(scene, folder):
                return collect(scene, folder, data, fk, execute, refs)

            status("smoke", scene=cal[0]["index"])
            probe = calibration(cal[0], out)
            obs = base.observe(data, cal[0])
            from select_single import cached, winners

            smoke_rows = {}
            for name, plan in SMOKE_PLANS.items():
                timed = execute(obs, name, plan)
                traced = execute(obs, name, plan, trace=str(out / "traces" / "smoke" / name))
                inspect_trace(traced, max_items=4)
                if not equal(timed, traced):
                    raise ValueError(f"{name} raw tracing changed inference")
                if name in ("future-only", "value-only"):
                    stage = name.split("-")[0]
                    raw = np.asarray(cached(probe, stage, plan[stage]), dtype=np.float32)
                    scores, winner = winners(raw[None])
                    if (
                        not np.allclose(timed["scores"], scores[0], rtol=0, atol=1e-6)
                        or int(winner[0]) != timed["winner"]
                    ):
                        raise ValueError(f"{name} cache reconstruction changed scores or winner")
                smoke_rows[name] = dict(
                    scores=timed["scores"],
                    winner=timed["winner"],
                    hash=timed["candidates_sha256"],
                    calls=total(plan),
                    time=timed["timing"]["decision_seconds"],
                )
            base.write(
                out / "smoke.json",
                dict(scene=cal[0]["index"], modes=smoke_rows, collection_seconds=probe["wall_seconds"]),
            )
            status("waiting_for_smoke_gate")
            base.waitfile(out / "go.json")

            if not shard:
                base.write(out / "calibration" / f"{cal[0]['index']:04}.json", probe)
            todo = [
                scene
                for scene in cal[shard::2]
                if not (out / "calibration" / f"{scene['index']:04}.json").exists()
            ]
            status("calibration", remaining=len(todo))
            if todo:
                primary = lambda scene: calibration(scene, out / "calibration")
                with calibration_pool(
                    primary, extra_planner, manifest["flags"], data, source["robot_xml"], out
                ) as dispatch:
                    dispatch(todo)
            base.write(out / "calibration_done.json", dict(scenes=10))
            status("waiting_for_selection")
            selection = base.waitfile(out / "selection.json")
            plans = selection["plans"]

            # Re-run each chosen plan with the native aggregation on all calibration scenes
            # before any evaluation can influence the choice.
            for i, scene in enumerate(cal[shard::2]):
                status("native_validation", completed=i, target=10, scene=scene["index"])
                index = scene["index"]
                path = out / "native_validation" / f"{index:04}.json"
                if path.exists():
                    continue
                obs = base.observe(data, scene)
                row = base.read(out / "calibration" / f"{index:04}.json")
                checked = {}
                for name in ("future-only", "value-only"):
                    plan = plans[name]
                    stage = name.split("-")[0]
                    direct = execute(obs, name, plan)
                    approximation, _ = winners(np.asarray([cached(row, stage, plan[stage])], np.float32))
                    if not np.allclose(direct["scores"], approximation[0], rtol=0, atol=1e-6):
                        raise RuntimeError(f"{name} cached scores fail direct replay at {index}")
                    if direct["candidates_sha256"] != row["official_hash"]:
                        raise RuntimeError(f"{name} changed action candidates at {index}")
                    gap = row["gaps_mm"][direct["winner"]]
                    checked[name] = dict(
                        gap_mm=gap,
                        exceed=gap > row["tau_mm"],
                        winner=direct["winner"],
                        scores=direct["scores"],
                    )
                base.write(path, dict(index=index, modes=checked))
            base.write(out / "validation_done.json", dict(scenes=10))
            status("waiting_for_evaluation")
            base.waitfile(out / "evaluate.json")

            team = heldout[shard::2]
            names = list(plans)
            for i, scene in enumerate(team):
                index = scene["index"]
                path = out / "evaluation" / f"{index:04}.json"
                if path.exists():
                    continue
                status("evaluation", completed=i, target=len(team), scene=index)
                obs = base.observe(data, scene)
                order = names[i % len(names) :] + names[: i % len(names)]
                if i // len(names) % 2:
                    order.reverse()
                timed = {n: execute(obs, n, plans[n]) for n in order}
                baseline = timed["official"]
                verify_historical(baseline, refs[str(index)])
                baseline_paths = action_paths(fk, baseline)
                reference_path = baseline_paths[baseline["winner"]]
                modes = {}
                for n in order:
                    result = timed[n]
                    if (
                        n in ("future-only", "value-only")
                        and result["candidates_sha256"] != baseline["candidates_sha256"]
                    ):
                        raise ValueError(f"{n} changed held-out input actions at {index}")
                    start = perf_counter()
                    trace_workers = []
                    if n in SMOKE_PLANS:
                        traced = execute(obs, n, plans[n], trace=str(out / "traces" / f"{index:04}" / n))
                        inspect_trace(traced, max_items=0)
                        if not equal(result, traced):
                            raise ValueError(f"Tracing altered held-out inference at {index}/{n}")
                        trace_workers = traced["workers"]
                    wrist = action_paths(fk, result)
                    selected_gap = float(base.distances(wrist[result["winner"]], reference_path))
                    modes[n] = dict(
                        winner=result["winner"],
                        scores=result["scores"],
                        candidate_hash=result["candidates_sha256"],
                        candidate_actions=result["candidate_actions"].tolist(),
                        selected_action=result["selected_action"],
                        candidate_mm=base.distances(wrist, baseline_paths).tolist(),
                        winning_gap_mm=selected_gap,
                        winning_exceeds=selected_gap > refs[str(index)]["tolerance_mm"],
                        actual_calls=base.measured_calls(result),
                        timing=base.timing_fields(result),
                        timed_workers=result["workers"],
                        trace_workers=trace_workers,
                        trace_collection_seconds=perf_counter() - start,
                    )
                base.write(
                    path,
                    dict(
                        index=index,
                        task=scene["job"][1],
                        modes=modes,
                        order=order,
                        native_rerank_tau_mm=refs[str(index)]["tolerance_mm"],
                    ),
                )
            base.write(out / "finished.json", dict(scenes=len(team)))
            status("complete", scenes=len(team))
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--host", choices=("juyu", "uai"), required=True)
    run(parser.parse_args())
