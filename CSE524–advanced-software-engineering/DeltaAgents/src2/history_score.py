"""Verify schedules, native outcomes and receipts after freezing each policy."""

import argparse
import hashlib
from collections import Counter
from statistics import mean, median

from history_context import ARMS, BASE, RUN, WORKERS, decide, frozen
from rounds import hit, observations, read, schedule, study, write
from tables import pairs, summarize
from verify import references, score_filters


def api_stats(folder):
    result = Counter()
    for name in ("review", "mutants1", "tests1"):
        receipt = read(folder / (name + ".json"))
        result[name + "_seconds"] = receipt["elapsed"]
        result["requests"] += 1
        result["attempts"] += receipt["attempts"]
        result["request_s"] += receipt["elapsed"]
        if name == "review":
            result["feedback_input"] += receipt["usage"]["input_tokens"]
        for f in (folder / "attempts").glob(f"{name}-*.json"):
            a = read(f)
            assert a["model"] == "gpt-6.2-sol" and a["tier"] == "fast"
            assert (
                a["reasoning"]["effort"] == "low" and a["digest"] == receipt["digest"]
            )
            result["responses"] += 1
            result["responded_input"] += a["usage"]["input_tokens"]
            result["responded_output"] += a["usage"]["output_tokens"]
        assert (folder / "attempts" / f"{name}-{receipt['attempts']}.json").exists()
        result["input2"] += receipt["usage"]["input_tokens"]
        result["output2"] += receipt["usage"]["output_tokens"]
        result["cached2"] += receipt["usage"]["input_tokens_details"]["cached_tokens"]
    return result


def evaluate(x, refdata, arm, native):
    k = x["c"]["case"]
    folder = RUN / arm / k
    record = decide(x, arm, offline=True, diagnostics=True)
    counts = api_stats(folder)
    pre, post, truth = refdata
    pp = record["pairs"]
    targets = [schedule(x, pp[: record["probe"]]), schedule(x, pp[record["probe"] :])]
    found = set()
    for stage, jobs in enumerate(targets, 1):
        keys = pairs({"tests": jobs})
        actual = keys & truth
        if native:
            run = read(folder / f"live-{stage}.json")
            assert jobs == run["tests"]
            if stage == 1:
                assert observations(x, x["pairs"], run) == x["obs"]
            r = score_filters(pre, post, run)
            counts.update(
                {
                    f: r[f]
                    for f in (
                        "scheduled",
                        "returned",
                        "rerun_comparable",
                        "rerun_disagreements",
                    )
                }
            )
            counts["builds"] += len(jobs)
            counts["native_sum_s"] += run["wall_seconds"]
            actual = {
                (m, t)
                for m, t in actual
                if run["mutants"][m]["outcomes"].get(t)
                == post["mutants"][m]["outcomes"][t]
                and run["original"].get(t) == post["original"][t]
            }
            assert len(actual) == r["observed_witness_pairs"]
        found.update(actual)
    counts["shown"] = len(record["shown"])
    counts["probes"] = record["probe"]
    counts["probe_hits"] = sum(map(hit, x["obs"].values()))
    row = dict(m=len({m for m, t in found}), hits=len(found), w=len(truth), **counts)
    for diag in ("no_bonus", "shown_only"):
        seq = record[diag]
        assert len(seq) == x["b"]
        seen = pairs({"tests": schedule(x, seq)}) & truth
        row[diag + "_m"] = len({m for m, t in seen})
        row[diag + "_hits"] = len(seen)
    row["found_mutants_digest"] = hashlib.sha256(
        "\n".join(sorted({m for m, t in found})).encode()
    ).hexdigest()
    return row


def score(partial=False):
    jobs = [frozen(c) for c in study.cases()]
    assert len(jobs) == 20 and sum(x["b"] for x in jobs) == 14038
    refs = {}
    prior_in, prior_out = 0, 0
    for x in jobs:
        k = x["c"]["case"]
        _, raw, pre, post, labels = references(x["c"])
        truth = {
            (m, t)
            for m, row in labels.items()
            for t in row["witnesses"]
            if raw["original"].get(t) is not None
        }
        refs[k] = pre, post, truth
        for kind in ("tests", "mutants"):
            r = read(BASE / k / f"live-{kind}0.json")
            assert r["tier"] == "fast"
            prior_in += r["usage"]["input_tokens"]
            prior_out += r["usage"]["output_tokens"]
    assert sum(len(t) for _, _, t in refs.values()) == 1153
    assert sum(len({m for m, _ in t}) for _, _, t in refs.values()) == 59
    assert sum(bool(t) for _, _, t in refs.values()) == 13
    t1 = read(BASE / "compact-clock.json")["infer1"]
    result = {
        "first_input": prior_in,
        "first_output": prior_out,
        "first_seconds": t1,
        "workers": WORKERS,
        "arms": {},
    }
    for arm in ARMS:
        path = RUN / arm
        native = (path / "cpu.json").is_file()
        if partial and not (path / "api.json").is_file():
            continue
        assert native or partial
        rows = {
            x["c"]["case"]: evaluate(x, refs[x["c"]["case"]], arm, native) for x in jobs
        }
        totals = Counter()
        for r in rows.values():
            totals.update({k: z for k, z in r.items() if k != "found_mutants_digest"})
        assert totals["requests"] == 60
        times = read(path / "api.json")
        if native:
            assert totals["scheduled"] == 14038
            times.update(read(path / "cpu.json"))
            times["batch_s"] = t1 + times["infer2"] + times["cpu1"] + times["cpu2"]
        summary = dict(
            **summarize(rows.values()),
            **times,
            **totals,
            native=native,
            total_input=prior_in + totals["input2"],
            total_llm_s=t1 + times["infer2"],
            feedback_median_s=median(r["review_seconds"] for r in rows.values()),
            max_request_s=max(
                r[k + "_seconds"]
                for r in rows.values()
                for k in ("review", "tests1", "mutants1")
            ),
            median_case_llm2_s=median(r["request_s"] for r in rows.values()),
        )
        replay = {}
        for diag in ("no_bonus", "shown_only"):
            replay[diag] = summarize(
                [
                    {"m": r[diag + "_m"], "hits": r[diag + "_hits"], "w": r["w"]}
                    for r in rows.values()
                ]
            )
        result["arms"][arm] = {
            "summary": summary,
            "cases": rows,
            "diagnostic_replay": replay,
        }
        print(
            arm,
            "native" if native else "replay",
            *[
                round(summary.get(k, -1), 3)
                for k in (
                    "mutants",
                    "witnesses",
                    "recall",
                    "shown",
                    "feedback_input",
                    "total_input",
                    "feedback_median_s",
                    "infer2",
                    "batch_s",
                    "attempts",
                    "rerun_disagreements",
                )
            ],
            flush=True,
        )
    d = result["arms"]
    if "none" in d:
        for arm, v in d.items():
            delta = (
                v["summary"]["feedback_input"] - d["none"]["summary"]["feedback_input"]
            )
            v["summary"]["history_input"] = delta
            if arm == "relevant":
                same = [k for k, r in v["cases"].items() if not r["probe_hits"]]
                for k in same:
                    assert (
                        read(RUN / arm / k / "review.json")["digest"]
                        == read(RUN / "none" / k / "review.json")["digest"]
                    )
                result["identical_inputs"] = same
                result["same_prompt_audit"] = {}
                for k in same:
                    paths = [RUN / a / k for a in ("none", "relevant")]
                    p, q = [
                        set(map(tuple, read(f / "schedule.json")["pairs"]))
                        for f in paths
                    ]
                    result["same_prompt_audit"][k] = {
                        "changed_pairs": len(p - q),
                        "altered_advice": read(paths[0] / "review.json")["answer"]
                        != read(paths[1] / "review.json")["answer"],
                        "delta_hits": v["cases"][k]["hits"]
                        - d["none"]["cases"][k]["hits"],
                    }

    if "full" in d:
        for arm, v in d.items():
            ds = [
                (r["hits"] - d["full"]["cases"][k]["hits"]) / r["w"] * 100
                for k, r in v["cases"].items()
                if r["w"]
            ]
            v["vs_full"] = {
                "win": sum(z > 0 for z in ds),
                "tie": ds.count(0),
                "loss": sum(z < 0 for z in ds),
                "mean_pp": mean(ds),
                "same_mutants": all(
                    row["found_mutants_digest"]
                    == d["full"]["cases"][k]["found_mutants_digest"]
                    for k, row in v["cases"].items()
                ),
            }
    if not partial:
        assert all(v["summary"]["native"] for v in d.values())
        assert all(v["summary"]["probes"] == 2578 for v in d.values())
        for k in d["full"]["cases"]:
            samples = {
                a: set(map(tuple, read(RUN / a / k / "schedule.json")["shown"]))
                for a in ARMS
            }
            assert not samples["none"]
            assert samples["random10"] <= samples["random25"] <= samples["full"]
            assert samples["relevant"] == samples["summary"] <= samples["full"]
    write(RUN / ("preview.json" if partial else "results.json"), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    score(parser.parse_args().partial)
