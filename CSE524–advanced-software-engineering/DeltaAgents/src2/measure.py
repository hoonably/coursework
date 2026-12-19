"""Summarize all four native runs and the replay ablations; no API calls."""

from collections import Counter
from statistics import mean
from rounds import read, write, OUT, study
from evaluate_rounds import evaluate, compact_score, extra_score


def time_usage(prefix):
    total = Counter()
    for file in OUT.glob("*/*.json"):
        data = read(file)
        if "usage" not in data or file.name.startswith("mask-"):
            continue
        group = (
            "file"
            if file.parent.name == "control"
            else "direct"
            if file.name.startswith("direct-")
            else "live"
            if file.name.startswith("live-")
            else "broad"
        )
        if group != prefix:
            continue
        total.update({k: data["usage"][k] for k in ("input_tokens", "output_tokens")})
        total["accepted_calls"] += 1
        total["retries"] += data["attempts"] - 1
    if prefix == "broad":
        path = OUT / "broad-clock.json"
        if not path.exists():
            # Async pilot overlapped stages. Report phase spans, not a pipeline stopwatch.
            spans = {}
            for phase in (1, 2):
                files = [
                    f
                    for f in OUT.glob("*/*.json")
                    if f.parent.name != "control"
                    and not f.name.startswith(("live-", "direct-", "mask-"))
                    and f.name.startswith("broad-") == (phase == 2)
                    and "usage" in read(f)
                ]
                spans["infer" + str(phase)] = max(
                    f.stat().st_mtime for f in files
                ) - min(f.stat().st_mtime - read(f)["elapsed"] for f in files)
            write(path, spans)
    else:
        path = OUT / (
            {"live": "compact", "file": "control", "direct": "direct"}[prefix]
            + "-clock.json"
        )
    clock = read(path)
    total["inference"] = sum(t for k, t in clock.items() if k.startswith("infer"))
    total["batch_elapsed"] = sum(clock.values()) if prefix != "broad" else None
    names = {
        "file": ["file"],
        "live": ["live-1", "live-2"],
        "direct": ["direct-1", "direct-2"],
        "broad": ["native1", "native2"],
    }[prefix]
    for case in study.cases():
        for name in names:
            r = read(OUT / case["case"] / (name + ".json"))
            total["native"] += r["wall_seconds"]
            total["setup"] += r["setup_seconds"]
            total["scheduled"] += sum(map(len, r["tests"].values()))
            total["mutant_runs"] += len(r["tests"])
            total["returned"] += sum(
                t is not None
                for a in r["mutants"].values()
                for t in a["outcomes"].values()
            )
    total["time_taken"] = total["native"] + total["inference"]
    assert total["scheduled"] == 14038
    return dict(total)


def main():
    evaluate()
    compact_score()
    extra_score()
    summary = {}
    for name, source, arm in [
        ("file", "extra", "fresh_file"),
        ("broad", "", "native"),
        ("live", "compact", "native"),
        ("direct", "extra", "direct"),
    ]:
        data = read(OUT / ((source + "-" if source else "") + "scores.json"))
        assert len(data) == 20
        positives = [r["scores"] for r in data if r["scores"]["all"][1]]
        summary[name] = dict(
            mutants=sum(s[arm][0] for s in positives),
            witnesses=sum(s[arm][1] for s in positives),
            mean_recall=100 * mean(s[arm][1] / s["all"][1] for s in positives),
            **time_usage(name),
        )
        print(name, summary[name])
    write(OUT / "comparison.json", summary)


if __name__ == "__main__":
    main()
