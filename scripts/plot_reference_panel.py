"""Create vector and raster figures from the complete, prespecified reference panel."""

import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path, help="Output stem (PDF and PNG are written)")
    args = parser.parse_args()
    rows = {}
    schemes = ("exponential", "upwind")
    for scheme in schemes:
        rows[scheme] = [
            json.loads((args.panel / f"{scheme}-{seed}.json").read_text()) for seed in range(42, 72)
        ]
        for seed, row in zip(range(42, 72), rows[scheme], strict=True):
            params = row.get("configuration", {})
            if (
                row.get("status") != "complete"
                or params.get("seed") != seed
                or params.get("transport_scheme") != scheme
                or params.get("steps") != 400
            ):
                raise ValueError(f"Missing or incompatible result: {scheme} seed {seed}")
    all_rows = [r for condition in rows.values() for r in condition]
    shared = [
        {k: v for k, v in r["configuration"].items() if k not in ("seed", "transport_scheme")}
        for r in all_rows
    ]
    if len({r["git_commit"] for r in all_rows}) != 1 or any(c != shared[0] for c in shared):
        raise ValueError("Mixed source or configuration in reference panel")

    colors = ("#1f6398", "#983e0f")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.45), layout="constrained")
    panels = (
        ("deposited_cells", "Deposited aggregates"),
        ("minimum_gap_cells", "Remaining gap [lattice cells]"),
    )
    for i, (key, label) in enumerate(panels):
        ax = axs[i]
        for a, b in zip(rows["exponential"], rows["upwind"], strict=True):
            ax.plot(
                (0, 1),
                (a["metrics"][key], b["metrics"][key]),
                color="#698196",
                alpha=0.26,
                lw=0.65,
                zorder=1,
            )
        for index, scheme in enumerate(schemes):
            values = [r["metrics"][key] for r in rows[scheme]]
            ax.scatter(
                [index] * 30,
                values,
                s=17,
                color=colors[index],
                edgecolors="#ffffff",
                linewidths=0.35,
                alpha=0.85,
                zorder=2,
            )
        ax.set_xticks((0, 1), ("Exponential", "Legacy upwind"))
        ax.set_xlim(-0.27, 1.27)
        ax.set_ylabel(label)
        ax.set_title("AB"[i], loc="left", fontweight="bold")
        ax.grid(axis="y", color="#e5ecf0", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Reference growth: 30 matched seeds, 400-step horizon", fontsize=11, color="#152531"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.output.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
