"""Generate the presentation grade-distribution plot from saved results."""

import gzip
import json
from collections import Counter
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT / "reproduction/main/project-20"
BLUE, RED, GRAY, INK = "#165e82", "#a84622", "#69737c", "#19252d"
mpl.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#89939a",
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def grade_figure(grades):
    fig, ax = plt.subplots(figsize=(3.0, 1.85))
    for j, (name, color, label) in enumerate(
        [("qwen8", GRAY, "Qwen3-8B"), ("sol", BLUE, "GPT-6.2 Sol (Low)")]
    ):
        counts = Counter(int(x) for row in grades[name]["rows"] for x in row["answer"]["grades"])
        n = sum(counts.values())
        ax.bar(
            [x + (j - 0.5) * 0.35 for x in range(5)],
            [counts[x] / n for x in range(5)],
            width=0.32,
            label=label,
            color=color,
            hatch="//" if j == 0 else "",
            edgecolor="white",
            linewidth=0.4,
        )
    ax.set_xticks(range(5))
    ax.set_xlabel("Score given to a test")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Percentage of scores")
    ax.legend(loc="upper right", fontsize=8.3, frameon=False)
    fig.savefig(
        ROOT / "reproduction/appendix/test_grade_distribution.pdf",
        bbox_inches="tight",
        pad_inches=0.04,
    )
    plt.close(fig)


if __name__ == "__main__":
    with gzip.open(DATA / "test-reserve/model-grades.json.gz", "rt") as stream:
        grades = json.load(stream)
    grade_figure(grades)
