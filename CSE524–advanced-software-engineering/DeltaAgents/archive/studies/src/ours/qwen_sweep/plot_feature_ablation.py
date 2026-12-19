"""Plot the saved feature ablation against the corresponding published model."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from display_names import SOL_LOW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = json.loads(args.results.read_text())
    model = data["model"]
    reference = "published_sol_xgb" if model == SOL_LOW else "published_qwen_xgb"
    direct = "sol_direct" if model == SOL_LOW else "qwen_direct"
    methods = [
        ("Change-line distance", data["metrics"]["change_line_distance"], "#728094", ":"),
        (f"Original {model} + XGBoost", data["metrics"][reference], "#394F78", "--"),
        (f"{model} direct ranking", data["metrics"][direct], "#70539E", "-"),
        ("MuDelta static subset, weight 1", data["cpu_controls"]["mudelta_subset:0:1"]["metrics"], "#187568", "-"),
        (f"Combined static + selected {model} features",
         data["metrics"]["tuned_combined_plus_semantics"], "#B44326", "-."),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5), dpi=165, sharey=True)
    fig.subplots_adjust(left=.09, right=.97, top=.78, bottom=.25, wspace=.18)
    fig.text(.09, .94, "Recall by per-commit review budget", color="#18253A", fontsize=20, fontweight="bold")
    fig.text(.09, .875, f"{model} feature ablation  ·  chronological XGBoost  ·  CPU",
             color="#526176", fontsize=11)
    maximum = max(metrics[window]["recall"][-1] for _, metrics, _, _ in methods for window in ("all", "latest"))
    for ax, (window, title) in zip(axes, (("all", "All 50 commits · 76 confirmed"),
                                         ("latest", "Latest 12 commits · 20 confirmed")), strict=True):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set(xlabel="Maximum candidates reviewed per commit (K)", xlim=(0, 50),
               ylim=(0, min(1.04, max(.8, maximum * 1.12))), xticks=(0, 5, 10, 20, 30, 40, 50))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dfe5ec")
        ax.set_axisbelow(True)
        for label, metrics, color, style in methods:
            ax.step(range(51), metrics[window]["recall"], where="post", label=label,
                    color=color, linestyle=style, linewidth=2.2)
    axes[0].set_ylabel("Recall of confirmed relevant mutants")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .055), ncol=2, frameon=False, fontsize=10)
    fig.savefig(args.results.with_name("recall.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
