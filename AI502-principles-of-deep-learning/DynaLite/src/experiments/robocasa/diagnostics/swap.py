"""Use four logical proposal streams on two GPUs. No new draws or episode seeds."""

import multiprocessing as mp
import os
import time
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from design import NATIVE, total
from gpu import reserve
from protocol import load, save

ROOT = Path(__file__).resolve().parent
PLANNER = ROOT.parent / "robocasa"


class MapQueue:
    def __init__(self, q, lane):
        self.q, self.lane = q, lane

    def put(self, p):
        p["gpu_id"] = self.lane
        self.q.put(p)


def dual_worker(lane, cfg, stats, tq, rq, eq, stop):
    from cosmos_policy.experiments.robot import cosmos_utils as cu
    from worker import Profile
    from worker import worker as run

    dev = lane % 2
    cfg.seed += lane - dev
    orig = cu.aggregate_value_predictions
    publish = Profile.publish
    draws = []

    def agg(all_value_predictions, *args, **kw):
        draws[:] = [float(v.item()) for v in all_value_predictions]
        return orig(all_value_predictions, *args, **kw)

    def save_profile(self):
        return dict(publish(self), raw_values=list(draws))

    with (
        patch.object(cu, "aggregate_value_predictions", agg),
        patch.object(Profile, "publish", save_profile),
    ):
        run(dev, cfg, stats, tq, MapQueue(rq, lane), MapQueue(eq, lane), stop)


def cases():
    for lost in (True, False):
        for p in sorted((ROOT / "logs").iterdir()):
            a, b = [load(p / (m + ".json")) for m in ("full", "value")]
            if bool(a["success"]) != lost or bool(b["success"]) == lost:
                continue
            i = next(
                i
                for i, (x, y) in enumerate(zip(a["decisions"], b["decisions"]))
                if x["executed_actions"] != y["executed_actions"]
            )
            assert a["decisions"][i]["winner"] != b["decisions"][i]["winner"]
            yield p.name, a, b, i


def package(q):
    return dict(
        values=list(map(float, q["scores"])),
        winner=int(q["winner"]),
        seconds=q["seconds"],
        calls=q["calls"],
        draws=[w["raw_values"] for w in q["workers"]],
        candidates=q["actions"].tolist(),
    )


def run_case(rc, cfg, planner, vplan, case):
    import rc_sim
    from study import advance, reset

    name, a, b, i = case
    out = ROOT / "out" / (name + ".json")
    if out.exists():
        return
    cfg = replace(cfg, task_name=a["task"])
    print("CASE", name, "first diff", i + 1, flush=True)
    env, raw, text, info = reset(rc, cfg, a["episode"], calibration=False)
    try:
        assert all(a[k] == b[k] == v for k, v in info.items()), (info, a["fingerprint"])
        steps = 0
        limit = rc.TASK_MAX_STEPS[a["task"]]
        seq = a["decisions"][:i]
        for d in seq:
            raw, n, done = advance(env, np.asarray(d["executed_actions"]), limit - steps)
            assert not done
            steps += n
        obs = rc.prepare_observation(raw, cfg.flip_images)
        pair = {
            "name": name,
            "loss": bool(a["success"]),
            "decision": i + 1,
            "state": rc_sim.fingerprint(env),
            **info,
        }
        for key, plan, ref in [("full", NATIVE, a), ("value", vplan, b)]:
            q = planner.query(obs, text, plan)
            d = ref["decisions"][i]
            z = package(q)
            z["score_error"] = float(np.max(np.abs(np.asarray(z["values"]) - d["values"])))
            z["action_error"] = float(
                np.max(
                    np.abs(
                        q["actions"][q["winner"]][: len(d["executed_actions"])] - d["executed_actions"]
                    )
                )
            )
            pair[key] = z
            print(
                "MATCH?",
                key,
                z["winner"],
                d["winner"],
                z["score_error"],
                z["action_error"],
                [len(x) for x in z["draws"]],
                flush=True,
            )
        pair["same_candidates"] = pair["full"]["candidates"] == pair["value"]["candidates"]
        save(ROOT / "check" / (name + ".json"), pair)
        assert pair["same_candidates"]
        for key, ref in [("full", a), ("value", b)]:
            z = pair[key]
            assert (
                z["winner"] == ref["decisions"][i]["winner"]
                and max(z["score_error"], z["action_error"]) <= 1e-6
            ), name
        start = time.time()
        state = dict(
            name=name,
            task=a["task"],
            episode=a["episode"],
            decision=i + 1,
            full_success=a["success"],
            value_success=b["success"],
            **info,
        )
        seq = list(seq)
        while steps < limit:
            k = len(seq)
            if k == i:
                z = pair["full"]
            else:
                z = package(planner.query(rc.prepare_observation(raw, cfg.flip_images), text, vplan))
            act = np.asarray(z["candidates"][z["winner"]])
            raw, n, done = advance(env, act, limit - steps)
            steps += n
            seq.append(
                dict(
                    winner=z["winner"],
                    values=z["values"],
                    draws=z["draws"],
                    calls=z["calls"],
                    executed_actions=act[:n].tolist(),
                )
            )
            save(
                ROOT / "progress.json",
                dict(state, chunk=k + 1, steps=steps, limit=limit, seconds=time.time() - start),
            )
            if done:
                break
        result = dict(state, steps=steps, success=bool(done), decisions=seq, seconds=time.time() - start)
        save(out, result)
        print("COMPLETE", name, done, steps, result["seconds"], flush=True)
    finally:
        env.close()


def main():
    import worker
    from study import configure

    vplan = load(PLANNER / "selected.json")["modes"]["value"]
    assert total(NATIVE) == 224
    chosen = list(cases())
    assert len(list((ROOT / "logs").iterdir())) == 150
    with ExitStack() as ctx:
        reserve(ctx, "swap", size=2)
        rc, cfg = configure(Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"]).parent)
        cfg.parallel_timeout = 180
        with patch.object(worker, "worker", dual_worker):
            planner = worker.Planner(cfg, ROOT / "request.json")
        ctx.callback(planner.close)
        for case in chosen:
            run_case(rc, cfg, planner, vplan, case)
    print("DONE", len(chosen), flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
