"""Run with --refresh in the experiment environment, then without it with matplotlib."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "filtering.json"


def extract():
    sys.path.insert(0, str(ROOT / "src2"))
    from verify import references, study

    runs = [
        ROOT / ".local" / p
        for p in ("qwen-conditional/relevant", "conditional-20/conditional")
    ]
    rows = {}
    for c in study.cases():
        _, raw, pre, post, labels = references(c)
        truth = {
            (m, t)
            for m, v in labels.items()
            for t in v["witnesses"]
            if raw["original"].get(t) is not None
        }
        relevant = {m for m, _ in truth}
        tested, detected = [], []
        for run in runs:
            jobs, found = set(), set()
            for stage in (1, 2):
                r = study.read(run / c["case"] / f"live-{stage}.json")
                for m, tests in r["tests"].items():
                    for t in tests:
                        jobs.add(m)
                        if (
                            (m, t) in truth
                            and r["original"].get(t) == post["original"][t]
                            and r["mutants"][m]["outcomes"].get(t)
                            == post["mutants"][m]["outcomes"][t]
                        ):
                            found.add(m)
            tested.append(jobs & relevant)
            detected.append(found)
        shared = tested[0] & tested[1]
        rows[c["case"]] = [
            len(relevant),
            *map(len, tested),
            len(shared),
            *(len(s & shared) for s in detected),
        ]
    assert len(rows) == 20
    DATA.write_text(
        json.dumps(
            dict(
                columns=[
                    "known",
                    "tested_qwen",
                    "tested_sol",
                    "shared",
                    "exposed_qwen",
                    "exposed_sol",
                ],
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


def plot():
    import matplotlib.pyplot as plt

    values = json.loads(DATA.read_text())["rows"].values()
    n, q, s, common, q2, s2 = map(sum, zip(*values))
    plt.rcParams.update(
        {"font.family": "DejaVu Serif", "pdf.fonttype": 42, "font.size": 8}
    )
    fig = plt.figure(figsize=(3.32, 1.53))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 239), ylim=(0, 110))
    ax.axis("off")
    ink = "#182f39"
    for y, title, a, b, total in [
        (102, "Mutant filtering", q, s, n),
        (45, "Test filtering", q2, s2, common),
    ]:
        ax.text(1, y, title, weight="bold", fontsize=9, color=ink, va="center")
        ax.text(
            238,
            y,
            f"Gap: {100 * (b - a) / total:.2f} pp",
            color=ink,
            ha="right",
            va="center",
            weight="bold",
            fontsize=8,
        )
        for dy, name, k, color in [
            (17, "Qwen3-8B", a, "#526d83"),
            (33, "Sol", b, "#086b59"),
        ]:
            ax.text(1, y - dy, name, va="center", color=ink)
            ax.barh(y - dy, 110, left=51, height=9, color="#e6ecf0")
            ax.barh(y - dy, 110 * k / total, left=51, height=9, color=color)
            ax.text(
                238,
                y - dy,
                f"{k}/{total}  ({100 * k / total:.2f}%)",
                ha="right",
                va="center",
                color=ink,
            )
    ax.plot([1, 238], [56, 56], lw=0.55, color="#b7c6cb")
    fig.savefig(HERE / "filtering.pdf", metadata={"CreationDate": None})
    preview = ROOT / ".local/experiments-draft"
    preview.mkdir(exist_ok=True, parents=True)
    fig.savefig(preview / "filtering.png", dpi=300)


if __name__ == "__main__":
    extract() if "--refresh" in sys.argv else plot()
