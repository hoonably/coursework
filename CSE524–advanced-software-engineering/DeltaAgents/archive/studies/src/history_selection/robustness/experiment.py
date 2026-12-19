"""Replay archived selector inputs with controlled layouts and test two fixed policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import campaign
from acquire import lock
from cohort import CACHE, HERE, PROJECTS, cohort, digest, load, repository, save
from filtering import execute
from selection import budget, diversify, family, history_vectors

ARCHIVE = HERE / "results/full-cohort"
WORK = CACHE / "selection-robustness"
MODES = ("no_history", "grouped_history", "rolling_groups")
LAYOUTS = ("ascending", "descending", "hashed")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature():
    prior = load(ARCHIVE / "provenance.json")
    return digest((prior["evidence_sha256"] + sha(Path(__file__)) +
                   "".join(sha(HERE / name) for name in sorted(prior["source_sha256"]))).encode())


def folders():
    return [Path(p) / case["post"][:12] for p in PROJECTS for case in cohort(p)]


def extract(base):
    archive = ARCHIVE / "observations.tar.gz"
    prior = load(ARCHIVE / "provenance.json")
    if sha(archive) != prior["evidence_sha256"]:
        raise ValueError("Published input archive checksum changed")
    for name, expected in prior["source_sha256"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Baseline scoring or execution source changed: {name}")
    registered = set(folders())
    with tarfile.open(archive) as tar:
        items = [m for m in tar if Path(*Path(m.name).parts[:2]) in registered and m.isfile()]
        tar.extractall(base, members=items, filter="data")
    if len(registered) != 34 or any(not (base / f / "plan.json").is_file() for f in registered):
        raise ValueError("Incomplete archive")


@lru_cache(maxsize=512)
def hashed_key(key):
    return digest(("mgdm-layout-v1/" + key).encode())


def arrange(value, layout):
    if isinstance(value, list):
        return [arrange(x, layout) for x in value]
    if not isinstance(value, dict):
        return value
    keys = sorted(value, key=hashed_key if layout == "hashed" else None,
                  reverse=layout == "descending")
    return {k: arrange(value[k], layout) for k in keys}


def render(prompt, layout):
    data = json.loads(prompt)
    output = json.dumps(arrange(data, layout), ensure_ascii=False)
    if json.loads(output) != data:
        raise ValueError("Layout changed prompt values")
    return output


def ranking(ids, margins, groups=None):
    if set(ids) != set(margins):
        raise ValueError("Incomplete model ranking")
    order = sorted(ids, key=lambda key: (-margins[key], key))
    return diversify(order, groups) if groups is not None else order


def hybrid(rule, model, k):
    anchors = rule[:(k+1)//2]
    retained = set(anchors)
    return (anchors + [key for key in model if key not in retained])[:k]


def inputs(folder):
    plan = load(folder / "plan.json")
    pre = load(folder / "pre.json")
    vectors = history_vectors(pre)
    ids = [r["id"] for r in plan["candidates"]]
    groups = {key: family(vectors[key], key) for key in ids}
    order = sorted(plan["candidates"], key=lambda r: (-len(vectors[r["id"]]["killed"]), r["distance"], r["id"]))
    rule = [r["id"] for r in order]
    k = budget(len(ids))
    if rule[:k] != load(folder/"static.json")["selections"]["parent_kill_count"]:
        raise ValueError("Parent rule differs from published selection")
    base = load(folder/"model.json")
    rolling = load(folder/"decisions.json")["rolling"]
    sources = {m: rolling if m == "rolling_groups" else base for m in MODES}
    canon = {}
    for mode, src in sources.items():
        canon[mode] = ranking(ids, src["margins"][mode], None if mode == "no_history" else groups)
        if canon[mode][:k] != src["selections"][mode]:
            raise ValueError("Canonical replay did not recover published selection")
    return plan, pre, ids, groups, rule, sources, canon


def initialise(queue, batch, work):
    # The shared worker initializer writes hardware receipts relative to WORK.
    campaign.WORK = work
    campaign.initialise(queue, batch)


def gpu_case(folder, out):
    plan, _, ids, groups, _, sources, _ = inputs(folder)
    k = budget(len(ids))
    data = {"hardware": campaign.hardware, "started": stamp(), "layouts": {}}
    for layout in LAYOUTS[1:]:
        modes = {}
        for mode in MODES:
            raw = sources[mode]["prompts"][mode]
            if len(raw) != len(ids):
                raise ValueError("Missing archived prompt")
            for prompt in raw:
                if render(prompt, "ascending") != prompt:
                    raise ValueError("Archived prompt is not canonical")
            prompts = [render(p, layout) for p in raw]
            vals, cost = campaign.agent.scores(prompts)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("Non-finite model scores")
            margins = dict(zip(ids, vals, strict=True))
            order = ranking(ids, margins, groups if mode != "no_history" else None)
            modes[mode] = {"margins": margins, "selected": order[:k], "cost": cost,
                           "prompt_sha256": digest(json.dumps(prompts, ensure_ascii=False).encode())}
        data["layouts"][layout] = modes
    save(out, {**data, "ended": stamp(), "post": plan["post"]})


def native_case(folder, out):
    plan, pre, ids, _, rule, _, canon = inputs(folder)
    k = budget(len(ids))
    tests = sorted(t for t, value in pre["original"].items() if value is not None)
    selected = {"parent_kill_count": rule[:k], "hybrid": hybrid(rule, canon["rolling_groups"], k)}
    if any(len(set(seq)) != k for seq in selected.values()):
        raise ValueError("Selection budget mismatch")
    # Freeze choices before any current test result is available to this worker.
    save(out.parent / "selections.json", {"post": plan["post"], "selected": selected})
    start = stamp()
    runs = execute(plan, REPOS[plan["project"]], {name: {key: tests for key in seq} for name, seq in selected.items()})
    save(out, {"post": plan["post"], "started": start, "ended": stamp(), "runs": runs})


REPOS = {}


def native_init(repos):
    REPOS.update(repos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    gpus = [int(x) for x in args.gpus.split(",")]
    if len(gpus) != len(set(gpus)) or args.jobs < 1:
        parser.error("Specify distinct GPU indices and a positive worker count")
    sig = signature()
    run = WORK / sig
    run.mkdir(parents=True, exist_ok=True)
    with lock(run/"launch.lock"), TemporaryDirectory(dir=run) as tmp:
        root = Path(tmp)
        extract(root)
        cases = sorted(folders(), key=lambda f: -load(root/f/"plan.json")["eligible"])
        ids = {f: load(root/f/"plan.json")["post"] for f in cases}
        repos = {p: repository(p) for p in PROJECTS}
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        for gpu in gpus:
            queue.put(gpu)
        start = stamp()
        clock = monotonic()
        futures = {}
        with ProcessPoolExecutor(len(gpus), mp_context=ctx, initializer=initialise,
                                 initargs=(queue, 8, run)) as gp, ProcessPoolExecutor(
                args.jobs, mp_context=ctx, initializer=native_init, initargs=(repos,)) as cpu:
            for name, pool, fn in (("gpu", gp, gpu_case), ("native", cpu, native_case)):
                for f in cases:
                    dest = run / f / (name + ".json")
                    if dest.is_file() and load(dest)["post"] == ids[f]:
                        continue
                    futures[pool.submit(fn, root/f, dest)] = (str(f), name)
            failed = {}
            for fut in as_completed(futures):
                f, name = futures[fut]
                try:
                    fut.result()
                except Exception as exc:
                    failed[f+"/"+name] = repr(exc)
                print(stamp(), f, name, failed.get(f+"/"+name,"ok"), flush=True)
        attempt = {"started": start, "ended": stamp(), "wall_seconds": monotonic()-clock,
                   "new_jobs":len(futures), "failures":failed, "gpus":gpus, "native_workers":args.jobs,
                   "signature":sig, "source_archive_sha256":load(ARCHIVE/"provenance.json")["evidence_sha256"]}
        save(run/"attempts"/(start.replace(":","-")+".json"), attempt)
        if failed:
            raise SystemExit("Incomplete run, see attempt receipt")
        print(run, flush=True)


if __name__ == "__main__":
    main()
