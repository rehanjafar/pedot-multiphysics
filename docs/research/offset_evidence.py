"""Audit the original Fig. 3c/3d measurements; never infer a physical clock."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

from pedot_sim.literature import SOURCE_DOI, SOURCE_SHA256, curate_source, load_reference_tables

OFFSETS = (-1, -0.6, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.6, 1)


def signed_area(signal, ground):
    """Do not coerce a missing denominator or a negative measured area to symmetry."""
    if not all(math.isfinite(x) and x >= 0 for x in (signal, ground)):
        return None
    if signal + ground == 0:
        return None
    return (signal - ground) / (signal + ground)


def extract(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the reviewed version 1 source file")
    raw = list(csv.reader(io.StringIO(data.decode("cp1252")), delimiter=";"))
    traces, endpoints = [], []
    for i, voltage in enumerate(OFFSETS):
        col = 1 + 3 * i
        group = []
        for line, row in enumerate(raw[803:887], start=804):
            if not row[col] and not row[col + 1]:
                continue
            t, a, b = map(float, (row[0], row[col], row[col + 1]))
            status = "negative_area" if min(a, b) < 0 else ("empty" if a + b == 0 else "ok")
            group.append(
                dict(
                    offset_V=voltage,
                    time_s=t,
                    signal_mm2=a,
                    ground_mm2=b,
                    imbalance=signed_area(a, b),
                    quality=status,
                    source_row=line,
                    signal_column=col + 1,
                    ground_column=col + 2,
                )
            )
        traces.extend(group)
        final = group[-1]
        v, a, b, t = map(float, raw[889 + i][:4])
        if v != voltage or t != final["time_s"]:
            raise ValueError("Mismatched offset or contact timestamp")
        endpoints.append(
            dict(
                offset_V=v,
                time_s=t,
                signal_mm2=a,
                ground_mm2=b,
                imbalance=signed_area(a, b),
                source_row=890 + i,
                trace_row=final["source_row"],
                trace_imbalance=final["imbalance"],
                scale_signal=a / final["signal_mm2"],
                scale_ground=b / final["ground_mm2"],
            )
        )
    return traces, endpoints


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def draw(traces, endpoints, out):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    with mpl.rc_context(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "offset",
        }
    ):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(7.15, 3.15),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.35, 1]},
        )
        left, right = axes
        for ax in axes:
            ax.axhline(0, lw=0.7, color="#9098a4", zorder=0)
            ax.set_ylim(-1.04, 1.04)
            ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        left.set_ylabel("Projected area imbalance")
        left.set_title("a   During growth", loc="left", weight="bold")
        right.set_title("b   At contact", loc="left", weight="bold")
        left.set_xlabel("Elapsed time (s)")
        right.set_xlabel("Voltage offset (V)")
        for p in endpoints:
            v = p["offset_V"]
            color = "#ad501d" if v < 0 else "#135b8c"
            marker = "s" if v < 0 else "o"
            g = [r for r in traces if r["offset_V"] == v]
            left.plot(
                [r["time_s"] for r in g],
                [r["imbalance"] for r in g],
                color=color,
                lw=1.0,
                ls="--" if v < 0 else "-",
                alpha=0.9,
                label=("- offset" if v < 0 else "+ offset") if abs(v) == 1 else None,
            )
            left.plot(p["time_s"], p["trace_imbalance"], marker, color=color, ms=3)
            right.plot(v, p["imbalance"], marker, color=color, ms=5)
        left.legend(loc="lower right", ncols=2, fontsize=8, frameon=False)
        right.set_xticks([-1, -0.5, 0, 0.5, 1])
        for ext in ("png", "pdf", "svg"):
            meta = (
                {"CreationDate": None} if ext == "pdf" else {"Date": None} if ext == "svg" else {}
            )
            fig.savefig(out / f"offset_asymmetry.{ext}", dpi=450, metadata=meta)
        plt.close(fig)
        svg = out / "offset_asymmetry.svg"
        normalized = "\n".join(
            line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()
        )
        svg.write_text(normalized + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    traces, endpoints = extract(args.source)
    tables, metadata = load_reference_tables()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    fresh = curate_source(args.source, out / "rederived")
    if fresh["sections"] != metadata["sections"]:
        raise ValueError("The rederived tables and bundled evidence do not match")
    write_csv(out / "offset_traces.csv", traces)
    write_csv(out / "offset_endpoints.csv", endpoints)
    shutil.copyfile(Path(__file__).with_name("ATTRIBUTION.md"), out / "ATTRIBUTION.md")
    draw(traces, endpoints, out)
    scales = [p[k] for p in endpoints for k in ("scale_signal", "scale_ground")]
    result = {
        "source": SOURCE_DOI,
        "source_sha256": SOURCE_SHA256,
        "rederived_rows": {k: len(v) for k, v in tables.items()},
        "trace_rows": len(traces),
        "negative_area_rows": sum(t["quality"] == "negative_area" for t in traces),
        "empty_rows": sum(t["quality"] == "empty" for t in traces),
        "endpoint_sign_matches": sum(p["imbalance"] * p["offset_V"] > 0 for p in endpoints),
        "endpoint_rows": len(endpoints),
        "scale_range_3d_over_3c": [min(scales), max(scales)],
        "max_abs_imbalance_difference": max(
            abs(p["imbalance"] - p["trace_imbalance"]) for p in endpoints
        ),
        "claim": "Descriptive offset contrast, not independent replication or calibration.",
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("matplotlib", "pandas", "numpy")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sha256": {
            p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
    }
    (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
