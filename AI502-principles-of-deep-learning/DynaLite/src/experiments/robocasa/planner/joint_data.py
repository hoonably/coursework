"""Cache conditional scores once per action placement, then replay winning paths."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from design import NATIVE, choices
from protocol import cal_cases, load, save
from select_single import winners
from study import delta, snapshot_case

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "joint"
GROUPS = ("action+future", "action+value", "future+value", "action+future+value")


def action_bank():
    return list(choices(NATIVE["action"][0]))


def digest(actions):
    return sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()


def raw_scores(row, plan):
    return np.array(
        [
            [worker[str(i)][str(plan["future"][i // 5])][str(v)] for i, v in enumerate(plan["value"])]
            for worker in row["scores"]
        ],
        dtype=np.float32,
    )


def inputs(i):
    path = ROOT / "calibration" / f"{i:02d}.json"
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        obs = {key: data[key] for key in ("primary_image", "secondary_image", "wrist_image", "proprio")}
        return load(path), obs, data["actions"], data["paths_mm"]


def check_cells(row, i, mask):
    assert row["index"] == i and row["mask"] == mask and len(row["scores"]) == 4
    for worker in row["scores"]:
        for j, full in enumerate(NATIVE["value"]):
            values = worker[str(j)]
            assert set(map(int, values)) == set(choices(NATIVE["future"][j // 5]))
            for part in values.values():
                assert set(map(int, part)) == set(choices(full))
                assert all(0 <= x <= 1 for x in part.values())


def cache(planner, i, mask):
    path = OUT / "raw" / str(i) / f"{mask}.json"
    saved, obs, actions, _ = inputs(i)
    if path.exists():
        row = load(path)
    else:
        result = planner.query(obs, saved["text"], dict(NATIVE, action=[mask]), joint_cache=True)
        assert all(w["calls"] == 1695 + mask.bit_count() for w in result["workers"])
        a = result["actions"]
        row = dict(
            index=i,
            mask=mask,
            action_hash=digest(a),
            tau_mm=saved["tau_mm"],
            scores=[w["joint_scores"] for w in result["workers"]],
            actions=a.tolist(),
            dtype=str(a.dtype),
        )
        row = json.loads(json.dumps(row, allow_nan=False))
        scores, _ = winners(raw_scores(row, NATIVE)[None])
        np.testing.assert_allclose(scores[0], result["scores"], atol=1e-6, rtol=0)
        if mask == NATIVE["action"][0]:
            np.testing.assert_allclose(result["scores"], saved["official_scores"], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(a, actions)
    check_cells(row, i, mask)
    assert digest(np.asarray(row["actions"], dtype=row["dtype"])) == row["action_hash"]
    if not path.exists():
        save(path, row)


def motion(rc, cfg, planner, i):
    saved, obs, _, refs = inputs(i)
    env, actual, text, snap, info = snapshot_case(rc, cfg, planner, cal_cases()[i])
    try:
        assert info["fingerprint"] == saved["fingerprint"] and text == saved["text"]
        for key in obs:
            np.testing.assert_array_equal(obs[key], actual[key])
        ref = refs[saved["official_winner"]]
        for mask in action_bank():
            path = OUT / "cache" / str(i) / f"{mask}.json"
            if path.exists():
                row = load(path)
            else:
                row = load(OUT / "raw" / str(i) / path.name)
                acts = np.array(row.pop("actions"), dtype=row.pop("dtype"))
                assert digest(acts) == row["action_hash"] and row["tau_mm"] == saved["tau_mm"]
                row["gaps_mm"] = [delta(snap.path(a), ref) for a in acts]
            check_cells(row, i, mask)
            assert len(row["gaps_mm"]) == 4 and np.isfinite(row["gaps_mm"]).all()
            if mask == NATIVE["action"][0]:
                np.testing.assert_allclose(row["gaps_mm"], saved["gaps_mm"], atol=1e-6, rtol=0)
            if not path.exists():
                save(path, row)
    finally:
        env.close()


def validate_joint(planner, indices, plans):
    counts = dict.fromkeys(GROUPS, 0)
    for i in indices:
        saved, obs, _, _ = inputs(i)
        for mode in GROUPS:
            plan = plans[mode]
            row = load(OUT / "cache" / str(i) / f"{plan['action'][0]}.json")
            actual = planner.query(obs, saved["text"], plan)
            assert digest(actual["actions"]) == row["action_hash"]
            scores, _ = winners(raw_scores(row, plan)[None])
            np.testing.assert_allclose(scores[0], actual["scores"], atol=1e-6, rtol=0)
            assert scores.max() - scores[0, actual["winner"]] <= 2e-6
            counts[mode] += int(row["gaps_mm"][actual["winner"]] > saved["tau_mm"])
    return counts
