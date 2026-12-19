"""Render DynaLite's paper figures from the audited ALOHA and RoboCasa results."""

from render_tables import report_data

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[3] / "results/figure-data"
OUTPUT = ROOT.parents[3] / "results/figures"
# Match the Action, Future, and Value labels in the main method figure.
ACTION, FUTURE, VALUE = "#355F85", "#21746B", "#A24D2F"
COMBINED, PENDING = "#635A78", "#B22222"
INK, GRAY, LIGHT, GRID = "#222222", "#535d68", "#9aa5b1", "#dde2e7"

# Match the printed width so sizes below remain in points in the ACL PDF.
COLUMN_WIDTH = 3.03
PANEL_WIDTH = 0.49 * COLUMN_WIDTH
COLUMN_STYLE = {
    "axes.labelsize": 8.6,
    "axes.labelweight": "normal",
    "axes.labelpad": 2.1,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.82,
    "grid.linewidth": 0.50,
    "grid.color": "#d6dce1",
    "xtick.major.width": 0.78,
    "ytick.major.width": 0.78,
    "lines.linewidth": 1.18,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.86,
}


def load(path):
    return json.loads(Path(path).read_text())


def configure():
    # STIXGeneral is distributed with Matplotlib and is available on headless servers.
    for path in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(path)
    face = "Times New Roman" if "Times New Roman" in font_manager.get_font_names() else "STIXGeneral"
    plt.rcParams.update(
        {
            "font.family": face,
            "font.size": 8.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.60,
            "grid.linewidth": 0.45,
            "grid.color": GRID,
            "lines.linewidth": 1.20,
            "lines.markersize": 4,
            "xtick.major.width": 0.60,
            "ytick.major.width": 0.60,
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": face,
            "mathtext.it": f"{face}:italic",
            "mathtext.bf": f"{face}:bold",
            "mathtext.cal": f"{face}:italic",
            "mathtext.bfit": f"{face}:bold:italic",
            "mathtext.sf": face,
            "mathtext.tt": face,
            "mathtext.fallback": None,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 350,
            "axes.labelcolor": INK,
            "text.color": INK,
        }
    )


def clean(ax, grid_axis="y"):
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(axis="both", pad=2.7)
    ax.grid(axis=grid_axis)


def save(fig, name, *, column=False):
    fig.savefig(
        OUTPUT / f"{name}.pdf",
        facecolor="white",
        bbox_inches=None if column else "tight",
        pad_inches=0.035,
    )
    plt.close(fig)


STAGE_STYLES = (
    ("action-only", "Action", "action_wall_seconds", ACTION, "s"),
    ("future-only", "Future", "future_wall_seconds", FUTURE, "^"),
    ("value-only", "Value", "value_wall_seconds", VALUE, "o"),
)
MIXED_STAGES = (
    ("action+future", "A+F", "D", "-"),
    ("action+value", "A+V", "P", "--"),
    ("future+value", "F+V", "X", "-."),
    ("action+future+value", "A+F+V", "p", ":"),
)


def planning_motivation(panel):
    """Show two published operating points and our two four-proposal stage profiles."""
    published = load(DATA / "cosmos_policy_aloha.json")
    direct, plan = published["direct"], published["planning"]
    for mode in (direct, plan):
        if not np.isclose(np.mean(mode["scores"]), mode["mean_score"]):
            raise ValueError("Check the two ALOHA scores against Kim et al., Fig. 7")

    # These are discrete modes on different hardware allocations. Connecting the
    # points would imply measurements at intermediate inference times.
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 0.435, 1.38))
    fig.subplots_adjust(left=0.291, right=0.955, bottom=0.265, top=0.955)
    clean(ax)
    ax.set(
        xlim=(0, 5.48),
        ylim=(54, 77),
        xticks=[direct["seconds"], published["execution_seconds"], plan["seconds"]],
        xticklabels=[
            f"{direct['seconds']:.2f}",
            str(published["execution_seconds"]),
            f"{plan['seconds']:.2f}",
        ],
        yticks=[55, 60, 65, 70, 75],
        xlabel="Inference time (s)",
        ylabel="Mean task score",
    )
    ax.axvline(published["execution_seconds"], ls=(0, (3, 2)), lw=0.8, color=GRAY)
    for mode, name, color, marker, offset, align in (
        (direct, "Direct", GRAY, "o", (0, 12), "center"),
        (plan, "Planning", COMBINED, "D", (-4.4, 0), "right"),
    ):
        xy = (mode["seconds"], mode["mean_score"])
        ax.vlines(xy[0], 54, xy[1], color=color, lw=0.72, alpha=0.47)
        ax.plot(*xy, marker=marker, color=color, ms=4.4, zorder=3)
        ax.annotate(
            f"{name}\n{xy[1]:.1f}",
            xy,
            xytext=offset,
            textcoords="offset points",
            ha=align,
            va="center",
            color=color,
            fontsize=7.22,
            linespacing=1.05,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7),
        )
    ax.tick_params(labelsize=7.5, pad=1.35)
    ax.xaxis.label.set_size(8.1)
    ax.yaxis.label.set_size(8.1)
    save(fig, "intro-aloha-tradeoff", column=True)

    # Full-schedule measurements on 4 H200s. Keep the median decision time
    # separate from the sum of per-stage medians (see the timing appendix).
    aloha = load(DATA / "aloha_best_of_four.json")["modes"]["official"]["timing"]
    rc = panel["modes"]["full"]
    rows = [
        (
            "ALOHA",
            50 / 25,
            aloha["decision_seconds"]["p50"],
            [aloha[key]["p50"] for _, _, key, _, _ in STAGE_STYLES],
        ),
        (
            "RoboCasa",
            16 / 20,
            rc["p50_seconds"],
            [rc["stage_medians"][label.lower()] for _, label, _, _, _ in STAGE_STYLES],
        ),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH * 0.555, 1.38))
    fig.subplots_adjust(left=0.287, right=0.986, bottom=0.265, top=0.829)
    clean(ax, "x")
    ax.xaxis.grid(False)
    for i, (_, duration, total, times) in enumerate(rows):
        left = 0
        for (_, label, _, color, _), sec in zip(STAGE_STYLES, times, strict=True):
            ax.barh(i, sec, height=0.43, left=left, color=color, label=label if i == 0 else None)
            left += sec
        ax.vlines(total, i - 0.24, i + 0.24, lw=0.8, color=INK)
        ax.text(total + 0.09, i, f"{total:.2f}", va="center", ha="left", fontsize=7.6)
        ax.vlines(duration, i - 0.32, i + 0.32, lw=1.5, color="white")
        ax.vlines(duration, i - 0.32, i + 0.32, lw=0.85, color=INK, ls=(0, (2.3, 1.45)))
        ax.text(
            duration,
            i - 0.32,
            f"{duration:.1f}",
            va="bottom",
            ha="center",
            fontsize=7.1,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.18),
        )
    ax.set(
        xlim=(0, 3.82),
        ylim=(1.44, -0.7),
        xticks=[0, 1, 2, 3],
        yticks=[0, 1],
        yticklabels=[row[0] for row in rows],
        xlabel="Decision time (s)",
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7.35, pad=2.3)
    ax.tick_params(axis="x", labelsize=7.5, pad=1.35)
    ax.xaxis.label.set_size(8.1)
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.51, 1.015),
        ncol=3,
        handlelength=0.82,
        handletextpad=0.30,
        columnspacing=0.82,
        fontsize=7.35,
    )
    save(fig, "intro-planner-time", column=True)


def robocasa_edm_dynamics(diagnostic):
    protocol = diagnostic["protocol"]
    stages = (
        ("Action", ACTION, "-", "o"),
        ("Future", FUTURE, "--", "s"),
        ("Value", VALUE, "-.", "^"),
    )
    files = {
        "cos": ("direction", r"$\cos(v_i,v_1)$"),
        "ratio": ("magnitude", r"$\|v_i\|_2/\|v_1\|_2$"),
        "variation_rms": ("variation", r"$\mathrm{RMS}(\Delta v_i)/|\Delta\sigma_i|$"),
        "error": ("error", "Relative error (%)"),
    }
    for key, (name, ylabel) in files.items():
        fig, ax = plt.subplots(figsize=(1.5, 1.24))
        fig.subplots_adjust(left=0.255, right=0.946, bottom=0.28, top=0.96)
        clean(ax)
        ax.tick_params(axis="both", labelsize=6.8, pad=1.6, width=0.60, length=2.1)
        data = diagnostic[key]
        x = np.asarray(data["x"])
        is_error = key == "error"
        scale = 100 if is_error else 1
        for stage, color, dash, marker in stages:
            stats = data["stages"][stage]
            lower, center, upper = (scale * np.asarray(stats[k]) for k in ("q25", "median", "q75"))
            ax.fill_between(x, lower, upper, color=color, alpha=0.14, linewidth=0)
            ax.plot(
                x,
                center,
                color=color,
                linestyle=dash,
                linewidth=1.0,
                marker=marker if is_error else None,
                markersize=2.6,
            )
        ax.set_xscale("log")
        ax.set_ylabel(ylabel, fontsize=7.1, labelpad=1.6)
        if is_error:
            ax.set(xlim=(0.89, 23), ylim=(0, None))
            ax.set_xlabel("Calls per draw", fontsize=7.1, labelpad=1.6)
            ax.set_xticks(x, labels=[f"{v:g}" for v in x])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        else:
            ax.set(xlim=(max(diagnostic["cos"]["x"]), protocol["extended_sigma_min"]))
            ax.set_xlabel(r"Noise level $\sigma$", fontsize=7.1, labelpad=1.6)
            ticks = (80, 4, 0.2, 0.02)
            ax.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
            ax.axvline(
                protocol["native_sigma_min"],
                color="#69717b",
                linestyle=(0, (2, 2.6)),
                linewidth=0.74,
                zorder=0,
            )
            if key == "variation_rms":
                ax.set_yscale("log")
                ax.set_yticks((1e-5, 1e-3, 1e-1, 1e1))
            elif key == "cos":
                ax.set_yticks((0.90, 0.95, 1.00))
            else:
                ax.set_yticks((0.60, 0.80, 1.00))
        ax.minorticks_off()
        save(fig, f"robocasa-edm-{name}", column=True)

    handles = [
        Line2D([], [], color=color, linestyle=dash, label=stage) for stage, color, dash, _ in stages
    ]
    legend = plt.figure(figsize=(3.45, 0.22))
    legend.legend(
        handles=handles,
        loc="center",
        ncol=3,
        handlelength=2.05,
        labelcolor=[h.get_color() for h in handles],
        fontsize=8.4,
        columnspacing=1.6,
        handletextpad=0.6,
        borderpad=0,
    )
    save(legend, "robocasa-edm-legend", column=True)


def robocasa_schedules(comparison):
    n = comparison["trials"]
    if n != comparison["starts_per_task"] * len(comparison["tasks"]):
        raise ValueError("Missing RoboCasa starts")

    stages = (("action", ACTION), ("future", FUTURE), ("value", VALUE))
    marks = (
        ("full", "Full", "Full", GRAY, "o"),
        ("action", "A", "Action", ACTION, "s"),
        ("future", "F", "Future", FUTURE, "^"),
        ("value", "V", "Value", VALUE, "v"),
        *((key, label, label, COMBINED, marker) for key, label, marker, _ in MIXED_STAGES),
    )
    rows = [
        (comparison["modes"][key], short, label, color, marker)
        for key, short, label, color, marker in marks
    ]
    if len(comparison["modes"]) != len(rows):
        raise ValueError("Expected the full schedule and seven RoboCasa reductions")

    allocation, left = plt.subplots(figsize=(PANEL_WIDTH, 1.70))
    allocation.subplots_adjust(left=0.28, right=0.985, bottom=0.23, top=0.96)
    clean(left, "x")
    for i, (row, _, _, _, _) in enumerate(rows):
        provisional = row["provisional"]
        offset = 0
        for stage, color in stages:
            calls = row["stages"][("action", "future", "value").index(stage)]
            left.barh(i, calls, left=offset, height=0.54, color=color, alpha=0.92 if provisional else 1)
            offset += calls
        left.text(
            offset + 4, i, str(offset), va="center", color=PENDING if provisional else INK, fontsize=6.6
        )
    left.set(xlim=(0, 271), ylim=(7.65, -0.62), yticks=range(len(rows)), xticks=(0, 100, 200))
    left.set_yticklabels([label for _, label, _, _, _ in rows])
    for tick, (row, _, _, _, _) in zip(left.get_yticklabels(), rows):
        if row["provisional"]:
            tick.set_color(PENDING)
    left.axhline(3.5, color=GRID, lw=0.55)
    left.spines["left"].set_visible(False)
    left.tick_params(axis="both", labelsize=7, pad=1.3)
    left.tick_params(axis="y", length=0)
    left.set_xlabel("Calls per decision", fontsize=7.2)
    save(allocation, "fig03a-robocasa-allocation", column=True)

    fidelity, right = plt.subplots(figsize=(PANEL_WIDTH, 1.70))
    fidelity.subplots_adjust(left=0.30, right=0.98, bottom=0.23, top=0.96)
    clean(right)
    ref = 100 * comparison["modes"]["full"]["successes"] / n
    right.axhline(ref, ls=(0, (3, 2)), lw=0.75, c=GRAY, zorder=1)
    handles = []
    for row, _, label, color, marker in rows:
        provisional = row["provisional"]
        color = PENDING if provisional else color
        style = dict(
            marker=marker,
            color=color,
            markerfacecolor="white" if provisional or "+" in label else color,
            markeredgewidth=0.90,
            markersize=7.4 if label == "A+F+V" else 4.1,
            zorder=2 if label == "A+F+V" else 3,
            linestyle="none",
        )
        right.plot(row["speedup"], 100 * row["successes"] / row["trials"], **style)
        handles.append(Line2D([], [], label=label, **style))
    right.set(xlim=(0.91, 1.96), ylim=(59.15, 61.45), xticks=(1, 1.4, 1.8), yticks=(59.5, 60, 60.5, 61, 61.5))
    right.tick_params(axis="both", labelsize=7, pad=1.3)
    right.set_xlabel("Planning speedup (×)", fontsize=7.2)
    right.set_ylabel("Task success (%)", fontsize=7.2, labelpad=1.1)
    save(fidelity, "fig03b-robocasa-success", column=True)

    legend = plt.figure(figsize=(COLUMN_WIDTH, 0.34))
    for group, y in ((handles[:4], 0.74), (handles[4:], 0.24)):
        legend.legend(
            handles=group,
            loc="center",
            bbox_to_anchor=(0.50, y),
            ncol=4,
            fontsize=7.3,
            labelcolor=[handle.get_color() for handle in group],
            handlelength=0.85,
            handletextpad=0.35,
            columnspacing=1.12,
            borderpad=0,
        )
    save(legend, "fig03-robocasa-legend", column=True)


def gap_distributions():
    data = load(DATA / "gap_distributions.json")
    rc = report_data()["modes"]
    # Only RoboCasa includes a search over multiple stages.
    singles = ("action", "future", "value")
    data["aloha"] = {k: data["aloha"][k] for k in singles}
    data["robocasa"] = {k: rc[k]["gaps_mm"] for k in (*singles, *(m[0] for m in MIXED_STAGES))}
    for task, count in (("robocasa", rc["full"]["trials"]), ("aloha", 165)):
        if any(len(gaps) != count
               or not np.isfinite(gaps).all() for k, gaps in data[task].items()):
            raise ValueError(f"Invalid or missing {task} paths")

    def mixed_color(mode):
        return PENDING if rc[mode]["provisional"] else COMBINED

    styles = (
        ("action", "Action-only", ACTION, "-", 1.2),
        ("future", "Future-only", FUTURE, "-", 1.2),
        ("value", "Value-only", VALUE, "-", 1.2),
        *((mode, label, mixed_color(mode), dash, 0.92) for mode, label, _, dash in MIXED_STAGES),
    )
    last_tick = np.ceil(max(max(gaps) for panel in data.values() for gaps in panel.values()))

    for dataset, xlabel in (("aloha", "Wrist gap (mm)"), ("robocasa", "Gripper gap (mm)")):
        panel = data[dataset]
        fig, ax = plt.subplots(figsize=(PANEL_WIDTH, 1.52))
        fig.subplots_adjust(left=0.29, right=0.97, bottom=0.24, top=0.95)
        clean(ax)
        for mode, _, color, dash, stroke in styles:
            if mode not in panel:
                continue
            values, counts = np.unique(panel[mode], return_counts=True)
            cumulative = 100 * np.cumsum(counts) / counts.sum()
            ax.step(
                np.r_[0, values, last_tick],
                np.r_[0, cumulative, 100],
                where="post",
                color=color,
                ls=dash,
                lw=stroke,
                zorder=3 if color == PENDING else 4,
            )
        ax.set(
            xlim=(-0.16, last_tick),
            ylim=(-2, 104),
            xticks=np.arange(0, last_tick, 2),
            yticks=(0, 50, 100),
        )
        ax.set_xlabel(xlabel, fontsize=7.2)
        ax.set_ylabel("Cumulative (%)", fontsize=7.2, labelpad=1.2)
        ax.tick_params(axis="both", labelsize=7, pad=1.4)
        save(fig, f"gap-cdf-{dataset}", column=True)

    legend = plt.figure(figsize=(COLUMN_WIDTH, 0.34))
    handles = [
        Line2D([], [], label=label, color=color, ls=dash, lw=stroke)
        for _, label, color, dash, stroke in styles
    ]
    for group, y, x in ((handles[:3], 0.74, 0.50), (handles[3:], 0.24, 0.623)):
        legend.legend(
            handles=group,
            loc="center",
            bbox_to_anchor=(x, y),
            ncol=len(group),
            fontsize=7.1,
            labelcolor=[handle.get_color() for handle in group],
            handlelength=1.42,
            handletextpad=0.35,
            columnspacing=0.92,
            borderpad=0,
        )
    legend.text(0.04, 0.24, "RoboCasa only", ha="left", va="center", fontsize=7.1, color=INK)
    save(legend, "gap-cdf-legend", column=True)


def robocasa_calibration(data):
    for key, color, ticks in (
        ("action", ACTION, [1, 2, 3, 4, 5]),
        ("future", FUTURE, [3, 5, 7, 9]),
        ("value", VALUE, [15, 24, 33, 42]),
    ):
        fig, ax = plt.subplots(figsize=(1.96, 1.32))
        fig.subplots_adjust(left=0.265 if key == "action" else 0.16, right=0.94, bottom=0.30, top=0.94)
        clean(ax)
        frontier = data["frontiers"][key]
        calls = np.array([p["calls"] for p in frontier])
        y = np.array(
            [100 * p["exceeds"] / 80 if key == "action" else 100 * p["upper"] / 20 for p in frontier]
        )
        selected = data["selected"][key]["calls"]
        ax.axhline(10, lw=0.75, color=GRAY, linestyle=(0, (3, 2)))
        ax.plot(calls, y, color=color, marker="." if key != "value" else None, lw=1.15)
        ax.plot(
            selected, y[calls == selected].item(), marker="o", color=color, mfc="white", ms=4.3, zorder=5
        )
        pad = 0.078 * (ticks[-1] - ticks[0])
        ax.set(
            xlim=(ticks[0] - pad, ticks[-1] + pad), ylim=(-3, 51), xticks=ticks, yticks=(0, 10, 30, 50)
        )
        ax.tick_params(axis="both", labelsize=7.4, pad=1.6, length=2)
        ax.set_xlabel("Stage calls per proposal", fontsize=7.5)
        if key == "action":
            ax.set_ylabel("Above tolerance (%)", fontsize=7.5)
        save(fig, f"rc-calibration-{key}", column=True)


def first_divergence():
    """Compare paired rollouts, matched decisions and one-chunk interventions."""
    data = load(DATA / "first_divergence.json")

    def panel():
        fig, ax = plt.subplots(figsize=(2.08, 1.58))
        fig.subplots_adjust(left=0.235, right=0.96, bottom=0.26, top=0.945)
        clean(ax)
        return fig, ax

    fig, ax = panel()
    horizon = data["horizon"]
    x = np.arange(1, horizon + 1)
    report = report_data()
    for key, label, color, style, marker in (
        ("future", "Future-only", FUTURE, (0, (3.2, 1.5)), "^"),
        ("value", "Value-only", VALUE, "-", "o"),
        ("future+value", "Future + Value", COMBINED, "-.", "X"),
    ):
        starts = np.asarray(data["first_change"][key])
        assert len(starts) == report["trials"] and np.all((starts >= 0) & (starts <= horizon))
        assert np.count_nonzero(starts != 1) == report["modes"][key]["same_first_winner"]
        y = np.cumsum(np.bincount(starts, minlength=horizon + 1)[1:]) * 100 / len(starts)
        ax.step(x, y, where="post", color=color, ls=style, label=label, lw=1.05,
                marker=marker, markevery=[0, 9], ms=2.65, mew=0.4)
    ax.set(
        xlim=(0, horizon + 1.5),
        ylim=(-1, 103),
        xticks=[1, *range(10, horizon - 4, 10), horizon],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Decision index",
        ylabel="Diverged pairs (%)",
    )
    ax.legend(
        loc="lower right",
        borderaxespad=0.35,
        handlelength=1.7,
        handletextpad=0.4,
        labelspacing=0.28,
        borderpad=0,
        fontsize=7.35,
    )
    save(fig, "rc-first-divergence", column=True)

    fig, ax = panel()
    groups = data["margin_groups"]
    assert sum(g["n"] for g in groups) == sum(data["margin_audit"]["pooled"]["n"])
    rates = [100 * g["changes"] / g["n"] for g in groups]
    ax.bar(range(4), rates, color=VALUE, width=0.59, alpha=0.91)
    for i, rate in enumerate(rates):
        ax.text(i, rate + 1.15, f"{rate:.1f}", fontsize=7.6, ha="center", va="bottom")
    ax.set(
        xticks=range(4),
        xticklabels=["Q1", "Q2", "Q3", "Q4"],
        xlim=(-0.52, 3.52),
        ylim=(0, 53),
        yticks=[0, 10, 20, 30, 40, 50],
        xlabel="Value-only margin",
        ylabel="Winner changes (%)",
    )
    save(fig, "rc-margin-flips", column=True)

    fig, ax = panel()
    ax.grid(False)
    ax.grid(axis="x")
    pairs = data["mug_pairs"]
    assert len(pairs) == 8
    ax.axvspan(0, 40, ymax=0.815, color=FUTURE, alpha=0.075, lw=0)
    ax.axvline(40, ymax=0.815, color=GRAY, lw=0.75, ls=(0, (3, 2)))
    for i, item in enumerate(pairs):
        x, y = item["value_mm"], item["swap_mm"]
        ax.plot([x, y], [i, i], lw=0.86, color=LIGHT)
        ax.plot(x, i, "o", color=VALUE, ms=3.45, label="Value-only" if not i else None)
        ax.plot(y, i, "s", color=ACTION, ms=3, label="One swap" if not i else None)
    ax.set(
        yticks=range(len(pairs)),
        yticklabels=[f"{p['start']:02d}" for p in pairs],
        ylim=(7.6, -2.5),
        xlim=(-4, 192),
        xticks=[0, 40, 80, 120, 160],
        ylabel="Start ID",
        xlabel="Final offset (mm)",
    )
    ax.legend(
        loc="upper center",
        ncol=2,
        handlelength=0.6,
        columnspacing=0.6,
        handletextpad=0.3,
        borderaxespad=0.2,
        borderpad=0.1,
        fontsize=7.35,
    )
    save(fig, "rc-mug-swap", column=True)


def conditioning():
    from matplotlib.colors import LogNorm, LinearSegmentedColormap
    d = load(DATA / "conditioning50.json")
    blocks = d["blocks"]
    fig, ax = plt.subplots(figsize=(2.70, 1.58))
    fig.subplots_adjust(left=.20, right=.77, bottom=.26, top=.97)
    grid = np.array([[blocks[src+dst]["median"][0] if src+dst in blocks else np.nan
                      for src in "AFV"] for dst in "AFV"])
    cmap = LinearSegmentedColormap.from_list("gain", ["#eff5f9", "#90b3cb", "#234c71"])
    cmap.set_bad("#f4f4f4")
    im = ax.imshow(grid, norm=LogNorm(.002,.5), cmap=cmap, aspect="auto")
    for (i,j), v in np.ndenumerate(grid):
        label = "N/A" if np.isnan(v) else f"{v:.5f}" if i==j else f"{v:.3f}"
        ax.text(j,i,label,ha="center",va="center",fontsize=8,
                color="white" if i>j else GRAY if i<j else INK)
    ax.set(xticks=range(3),yticks=range(3),xticklabels=list("AFV"),yticklabels=list("AFV"),
           xlabel="Input stage",ylabel="Target stage")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im,cax=fig.add_axes([.80,.26,.027,.71]),ticks=[.01,.1])
    bar.ax.tick_params(labelsize=7,length=2)
    bar.ax.minorticks_off()
    save(fig,"conditioning-gain",column=True)

    fig, ax = plt.subplots(figsize=(2.70,1.58))
    fig.subplots_adjust(left=.20,right=.80,bottom=.26,top=.97)
    clean(ax)
    for key,color,style,marker in [("AF",ACTION,"-","o"),("AV",FUTURE,"--","s"),("FV",VALUE,"-.","^")]:
        b = blocks[key]
        ax.fill_between(d["sigma"],b["q25"],b["q75"],lw=0,color=color,alpha=.17)
        ax.plot(d["sigma"],b["median"],color=color,ls=style,marker=marker,ms=3,lw=1)
        ax.annotate(key[0]+"→"+key[1],(4,b["median"][-1]),xytext=(6,0),
                    textcoords="offset points",color=color,va="center",fontsize=8)
    ax.set(xscale="log",xlim=(88,3.7),ylim=(0,.5),xlabel=r"Noise level $\sigma$",ylabel="RMS gain")
    ax.set_xticks([80,40,20,10,4],labels=["80","40","20","10","4"])
    ax.minorticks_off()
    ax.tick_params(pad=2,length=2)
    save(fig,"conditioning-noise",column=True)


def main():
    configure()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    primary = report_data()

    edm = load(DATA / "robocasa_edm.json")
    plots = {
        "conditioning": (conditioning, ()),
        "first-divergence": (first_divergence, ()),
        "motivation": (planning_motivation, (primary,)),
        "edm": (robocasa_edm_dynamics, (edm,)),
        "schedules": (robocasa_schedules, (primary,)),
        "gap-distributions": (gap_distributions, ()),
        "calibration": (robocasa_calibration, (primary["calibration"],)),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=plots, help="Regenerate a single figure.")
    selected = parser.parse_args().only
    for key, (draw, args) in plots.items():
        if selected is None or key == selected:
            with plt.rc_context(COLUMN_STYLE):
                draw(*args)


if __name__ == "__main__":
    main()
