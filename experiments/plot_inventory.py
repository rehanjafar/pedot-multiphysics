"""Publication figure from measured compact-domain tables, with exact intervals."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from pedot_sim.waveform_study import summarize

STYLES = {3: ("#12698a", "o", "-"), 7: ("#ad4c25", "s", "--")}


def axes_style(ax, title):
    ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", pad=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(-0.045, 1.045)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", linewidth=0.5, color="#d9e0e4")
    ax.set_axisbelow(True)
    ax.tick_params(length=2.6, pad=3)


def risk(ax, frame, key, levels, title, xlabel):
    axes_style(ax, title)
    stats = summarize(frame).set_index("condition")
    assert len(stats) == 6 and stats.replicates.eq(30).all() and stats.steps.eq(400).all()
    for i, level in enumerate(levels):
        for amp, (color, marker, _) in STYLES.items():
            group = frame[(frame[key] == level) & (frame.amplitude_V == amp)]
            assert group.condition.nunique() == 1
            row = stats.loc[group.condition.iloc[0]]
            x = i + (-0.12 if amp == 3 else 0.12)
            ax.errorbar(
                x,
                row.risk,
                yerr=[[row.risk - row.exact95_low], [row.exact95_high - row.risk]],
                color=color,
                capsize=3,
                lw=1.1,
                marker=marker,
                ms=4.8,
                mec="white",
                mew=0.75,
            )
            ax.annotate(
                str(int(row.bridges)),
                (x, row.risk),
                xytext=(-6 if amp == 3 else 6, 0),
                textcoords="offset points",
                ha="right" if amp == 3 else "left",
                va="center",
                color=color,
                fontsize=7.3,
                fontweight="bold",
            )
    ax.set_xticks(range(len(levels)), [f"{x:g}" for x in levels])
    ax.set_xlim(-0.55, len(levels) - 0.45)
    ax.set_xlabel(xlabel)


def plot(first, replication, output):
    frame = pd.read_csv(first)
    repeat = pd.read_csv(replication)
    if set(frame.seed) & set(repeat.seed):
        raise ValueError("Overlapping seeds")
    mpl.rcParams.update(
        {
            "font.size": 8,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#818c97",
            "text.color": "#172636",
            "axes.labelcolor": "#263849",
            "xtick.color": "#344759",
            "ytick.color": "#344759",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "inventory",
        }
    )
    fig = plt.figure(figsize=(7.15, 5.55))
    top = fig.add_gridspec(1, 2, left=0.085, right=0.984, top=0.835, bottom=0.485, wspace=0.29)
    lower = fig.add_gridspec(1, 3, left=0.085, right=0.984, top=0.338, bottom=0.095, wspace=0.26)
    fig.text(0.035, 0.953, "First contact on a five-cell gap", fontsize=14, weight="bold")
    fig.text(
        0.035,
        0.909,
        "13 × 9 lattice   /   30 independent runs per condition   /   400 model steps",
        color="#43576a",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ls=style, label=f"{amp} V", ms=4.8)
            for amp, (c, m, style) in STYLES.items()
        ],
        ncol=2,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.993, 0.987),
        columnspacing=1,
    )
    a, b = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    risk(
        a,
        frame,
        "n_particles",
        [19, 47, 74],
        "A   Initial inventory",
        "Aggregates in 93 fluid cells",
    )
    a.set_ylabel("Contact by step 400")
    risk(
        b,
        repeat,
        "integration_dt",
        [1, 0.5, 0.25],
        "B   Independent replication at 47",
        "Integration cap (model steps)",
    )
    for i, n in enumerate((19, 47, 74)):
        ax = fig.add_subplot(lower[i])
        axes_style(ax, f"{'CDE'[i]}   {n} aggregates")
        for amp, (color, _, ls) in STYLES.items():
            group = frame[(frame.n_particles == n) & (frame.amplitude_V == amp)]
            times = group.loc[group.bridged, "elapsed_model_steps"]
            x = np.unique(np.r_[0, times, 400])
            y = np.array([1 - (times <= v).sum() / len(group) for v in x])
            ax.step(x, y, where="post", lw=1.5, ls=ls, color=color)
        ax.set_xlim(-3, 405)
        ax.set_xticks([0, 100, 200, 300, 400])
        if i == 0:
            ax.set_ylabel("Still unbridged")
        else:
            ax.tick_params(labelleft=False)
        if i == 1:
            ax.set_xlabel("Elapsed model steps")
    output.mkdir(exist_ok=True, parents=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"inventory-contact.{suffix}", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial_csv", "replication_csv", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    plot(args.initial_csv, args.replication_csv, args.output)
