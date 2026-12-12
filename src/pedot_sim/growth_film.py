"""Render a completed direct-wire experiment without advancing its solver."""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .dendrites import DendriteConfig, initial_electrodes, morphology_metrics
from .utils_io import load_json, runtime_provenance, save_json

FILES = ("metadata.json", "params.json", "metrics.json", "timeseries.csv", "morphology.npz")
GOLD, BLUE, INDIGO = "#b77b21", "#195b90", "#514291"
CAPTION = (
    "Recorded direct-wire lattice growth. Gold: initial wires; blue: driven-wire deposit; "
    "violet: grounded-wire deposit. One stochastic trajectory; not an ensemble estimate. "
    "Cell counts are neither physical mass nor calibrated area. "
    "Only orthogonally adjacent opposite conductors make contact."
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass
class Recording:
    settings: DendriteConfig
    states: np.ndarray
    times: np.ndarray
    gaps: np.ndarray
    deposits: np.ndarray
    hashes: dict
    provenance: dict

    @classmethod
    def read(cls, root):
        root = Path(root)
        hashes = {name: digest(root / name) for name in FILES}
        meta = load_json(root / "metadata.json")
        config = DendriteConfig(**load_json(root / "params.json"))
        config.validate()
        if (meta["status"], meta["seed"], meta["transport_scheme"]) != (
            "completed",
            config.seed,
            config.transport_scheme,
        ):
            raise ValueError("Expected a completed run with matching seed and transport")
        final = load_json(root / "metrics.json")
        with np.load(root / "morphology.npz", allow_pickle=False) as archive:
            frames, times = archive["snapshots"], archive["snapshot_times"]
            initial = initial_electrodes(config)
            if (
                times.ndim != 1
                or len(times) < 2
                or times[0] != 0
                or not np.isfinite(times).all()
                or not (np.diff(times) > 0).all()
                or frames.shape != (len(times), *initial.shape)
                or not np.array_equal(archive["initial_owner"], initial)
                or not np.array_equal(frames[0], initial)
                or not np.array_equal(frames[-1], archive["owner"])
            ):
                raise ValueError("Inconsistent snapshot times or geometry")
        with (root / "timeseries.csv").open(encoding="utf-8", newline="") as stream:
            rows = {float(row["step"]): row for row in csv.DictReader(stream)}
        gaps, counts = [], []
        previous = initial
        for frame, time in zip(frames, times, strict=True):
            if not np.isin(frame, (0, 1, 2)).all() or ((previous != 0) & (frame != previous)).any():
                raise ValueError("Recording lost or relabelled a conductor")
            count = np.count_nonzero(frame) - np.count_nonzero(initial)
            info = morphology_metrics(frame, initial, config.n_particles - count, config, time)
            if count > config.n_particles or (info["bridged"] and time != times[-1]):
                raise ValueError("Invalid inventory or continued growth after contact")
            if time:
                row = rows.get(time)
                if not row or any(
                    int(row[k]) != info[k]
                    for k in (
                        "minimum_gap_cells",
                        "deposited_cells",
                        "mobile_aggregates",
                        "left_deposited_cells",
                        "right_deposited_cells",
                    )
                ):
                    raise ValueError("Snapshot disagrees with time series")
            gaps.append(info["minimum_gap_cells"])
            counts.append(count)
            previous = frame
        if (
            times[-1] > config.steps
            or (not info["bridged"] and times[-1] != config.steps)
            or any(
                final[k] != info[k]
                for k in ("bridged", "deposited_cells", "minimum_gap_cells", "elapsed_model_steps")
            )
        ):
            raise ValueError("Final record does not match termination")
        return cls(
            config, frames, times, np.array(gaps), np.array(counts), hashes, meta["provenance"]
        )


def frame_map(times, count):
    """Zero-order hold; a frame cannot reveal an event from the future."""
    if count < 2:
        raise ValueError("Need at least two video frames")
    return np.searchsorted(times, np.linspace(0, times[-1], count), side="right") - 1


def plate(rec, output):
    """Render lattice cells as vector rectangles, never interpolated image samples."""
    fig = Figure(figsize=(7.1, 6.2), facecolor="white")
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[1, 1, 0.65],
        left=0.09,
        right=0.98,
        top=0.93,
        bottom=0.10,
        wspace=0.28,
        hspace=0.48,
    )
    for n, i in enumerate(frame_map(rec.times, 4)):
        ax = fig.add_subplot(grid[n // 2, n % 2])
        frame = rec.states[i]
        for y, x in zip(*np.nonzero(frame), strict=True):
            color = GOLD if rec.states[0, y, x] else BLUE if frame[y, x] == 1 else INDIGO
            ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color=color, linewidth=0))
        ax.set(xlim=(-0.5, frame.shape[1] - 0.5), ylim=(-0.5, frame.shape[0] - 0.5), aspect="equal")
        ax.set_title(
            f"{'ABCD'[n]}    Step {rec.times[i]:g}    /    {rec.deposits[i]} deposits",
            loc="left",
            size=8,
        )
        if n % 2 == 0:
            ax.set_ylabel("y (cells)", size=8)
        if n >= 2:
            ax.set_xlabel("x (cells)", size=8)
    for j, (series, title, color) in enumerate(
        [
            (rec.deposits, "E    Deposited cells", BLUE),
            (rec.gaps, "F    Remaining gap (cells)", INDIGO),
        ]
    ):
        ax = fig.add_subplot(grid[2, j])
        ax.step(rec.times, series, where="post", lw=1.3, color=color)
        ax.set_title(title, loc="left", size=8)
        ax.set_xlabel("Model step", size=8)
        ax.set_xlim(0, rec.times[-1])
        ax.set_ylim(0, max(1, max(series) * 1.06))
        ax.grid(axis="y", lw=0.4, color="#cdd7dd")
    for ax in fig.axes:
        ax.tick_params(labelsize=7, length=2, width=0.6)
        for spine in ax.spines.values():
            spine.set_color("#78909c")
            spine.set_linewidth(0.5)
    fig.legend(
        handles=[
            Patch(color=c, label=s)
            for c, s in [
                (GOLD, "Gold wires"),
                (BLUE, "Driven deposit"),
                (INDIGO, "Grounded deposit"),
            ]
        ],
        loc="upper center",
        ncols=3,
        frameon=False,
        fontsize=8,
    )
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for ext in ("pdf", "svg", "png"):
            fig.savefig(output / f"growth-chronology.{ext}", dpi=450)


@lru_cache(maxsize=512)
def tile(size, kind, neighbors):
    """Top-down shaded relief; all pigment stays inside the occupied square."""
    y, x = (np.indices((size, size)) + 0.5) / size
    d = [y, 1 - y, x, 1 - x]
    distances = np.stack(
        [a if not neighbors & 1 << k else np.ones_like(a) for k, a in enumerate(d)]
    )
    edge = distances.min(axis=0)
    normal = np.choose(distances.argmin(axis=0), [1.0, -0.85, 0.55, -0.5])
    light = np.exp(-edge * 11) * normal + 0.55 * np.exp(-(((edge - 0.08) / 0.06) ** 2))
    base = np.array([(181, 124, 48), (35, 71, 159), (70, 60, 157)])[kind]
    high = np.array([(255, 231, 154), (132, 226, 251), (176, 183, 255)])[kind]
    rgb = base + np.maximum(light, 0)[..., None] * (high - base)
    rgb *= (1 + np.minimum(light, 0) * 0.75)[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


@lru_cache(maxsize=32)
def font(size, face="DejaVuSans"):
    return ImageFont.truetype(str(Path(mpl.get_data_path()) / "fonts/ttf" / (face + ".ttf")), size)


class Scene:
    def __init__(self, rec, width):
        self.rec = rec
        self.first_seen = rec.times[np.argmax(rec.states != 0, axis=0)]
        self.width, self.height = width, width * 9 // 16
        self.scale = width / 1280
        y, x = np.indices((self.height, width), dtype=np.float32)
        envelope = np.exp(-((x / width - 0.48) ** 2 * 4 + (y / self.height - 0.48) ** 2 * 15))
        sky = np.array([6, 10, 18]) + envelope[..., None] * np.array([8, 15, 26])
        self.back = Image.fromarray(sky.astype(np.uint8))
        active_y = np.nonzero(rec.states[-1])[0]
        mid = (active_y.min() + active_y.max() + 1) / 2
        self.size = int(
            min(
                0.91 * width / rec.settings.nx,
                0.57 * self.height / np.ptp([active_y.min(), active_y.max() + 1]),
            )
        )
        if self.size < 4:
            raise ValueError("Recording is too dense for this resolution")
        self.left = (width - rec.settings.nx * self.size) // 2
        self.bottom = round(0.466 * self.height + self.size * mid)
        cfg = rec.settings
        draw = ImageDraw.Draw(self.back)
        self.text(draw, 60, 44, "PEDOT    /    DIRECT WIRE", 15, "#9ddbea")
        self.text(draw, 60, 88, "Dendritic growth", 35, "#f4f7fd", "DejaVuSerif")
        self.text(
            draw,
            1220,
            45,
            f"SEED {cfg.seed}    /    {cfg.transport_scheme.upper()}",
            15,
            "#b6c8df",
            anchor="rm",
        )
        self.text(
            draw,
            1220,
            85,
            f"{cfg.amplitude_V:g} V amplitude   ·   {cfg.offset_V:g} V offset"
            f"   ·   {cfg.period_steps:g} step period   ·   {cfg.duty_cycle:.0%} duty",
            16,
            "#e8edfa",
            anchor="rm",
        )
        self.text(
            draw,
            60,
            675,
            "2D lattice simulation   /   Illustrative relief, not measured depth",
            15,
            "#9dafc6",
        )
        self.text(
            draw, 1220, 675, "Blue: driven   /   Violet: grounded", 15, "#bacce0", anchor="rm"
        )

    def text(self, draw, x, y, value, size, color, face="DejaVuSans", anchor="lm"):
        draw.text(
            (x * self.scale, y * self.scale),
            value,
            font=font(round(size * self.scale), face),
            fill=color,
            anchor=anchor,
        )

    def image(self, i, *, chronology=False):
        # Blur only the virtual illumination. The silhouette is masked by raw occupancy.

        rec, s = self.rec, self.size
        frame = rec.states[i]
        kinds = np.where(rec.states[0], 0, np.where(frame, frame, -1))
        padded = np.pad(kinds, 1, constant_values=-1)
        image = self.back.copy()
        layer = Image.new("RGB", image.size)
        alpha = Image.new("L", image.size)
        mask_draw = ImageDraw.Draw(alpha)
        age = rec.times[i] - self.first_seen
        for y, x in zip(*np.nonzero(frame), strict=True):
            kind = kinds[y, x]
            mask = sum(
                1 << n
                for n, v in enumerate(
                    (padded[y + 2, x + 1], padded[y, x + 1], padded[y + 1, x], padded[y + 1, x + 2])
                )
                if v == kind
            )
            px, py = self.left + x * s, self.bottom - (y + 1) * s
            block = tile(s, int(kind), mask)
            if chronology and kind:
                f = 1 - self.first_seen[y, x] / rec.times[-1]
                rgb = np.array([129, 245, 240]) * (1 - f) + np.array([68, 64, 161]) * f
                block = Image.new("RGB", (s, s), tuple(rgb.astype(int)))
            elif kind and age[y, x] == 0:
                block = Image.blend(block, Image.new("RGB", (s, s), "#c4f8fc"), 0.56)
            layer.paste(block, (px, py))
            mask_draw.rectangle((px, py, px + s - 1, py + s - 1), fill=255)
        if not chronology:
            # Downsampled lighting pass; exact lattice footprint retained at output resolution.
            scale = 3
            reduced = alpha.resize(
                (image.width // scale, image.height // scale), Image.Resampling.BOX
            )
            z = (
                np.asarray(reduced.filter(ImageFilter.GaussianBlur(0.42 * s / scale)), dtype=float)
                / 255
            )
            gy, gx = np.gradient(z)
            light = np.clip((gy * 3 + gx * 2) * s / scale, -1, 1)
            yy, xx = np.indices(z.shape)
            strip = np.exp(-(((xx / z.shape[1] + yy / z.shape[0] * 0.5 - 0.41) / 0.085) ** 2))
            strip += np.exp(-(((xx / z.shape[1] + yy / z.shape[0] * 0.5 - 1.13) / 0.12) ** 2))
            gain = np.clip(0.84 + 0.25 * light + 0.32 * strip, 0.43, 1.36)
            intensity = Image.fromarray(np.uint8(176 * gain)).resize(image.size)
            from PIL import ImageChops

            layer = ImageChops.multiply(layer, intensity.convert("RGB")).point(
                [min(255, round(t * 255 / 176)) for t in range(256)] * 3
            )
        image.paste(layer, (0, 0), alpha)
        if chronology:
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, image.width, round(114 * self.scale)), fill="#070b13")
            self.text(draw, 60, 44, "PEDOT    /    FIRST RECORDED OCCUPANCY", 15, "#9ddbea")
            self.text(draw, 60, 88, "Deposition chronology", 35, "#f4f7fd", "DejaVuSerif")
            self.text(
                draw,
                1220,
                45,
                f"SEED {rec.settings.seed}    /    {rec.settings.transport_scheme.upper()}",
                15,
                "#b6c8df",
                anchor="rm",
            )
            self.text(
                draw,
                1220,
                85,
                f"Indigo: step 0    /    Cyan: step {rec.times[-1]:g}",
                16,
                "#e8edfa",
                anchor="rm",
            )
            draw.rectangle((0, round(652 * self.scale), image.width, image.height), fill="#070b13")
            self.text(
                draw,
                60,
                675,
                "2D lattice simulation   /   First observed step, not interpolated",
                15,
                "#9dafc6",
            )
        draw = ImageDraw.Draw(image)
        for x, value in (
            (60, f"Model step   {rec.times[i]:g}"),
            (465, f"Deposited   {rec.deposits[i]} / {rec.settings.n_particles}"),
            (920, f"Gap   {rec.gaps[i]} cells" if rec.gaps[i] else "First contact"),
        ):
            self.text(draw, x, 595, value, 21, "#ecf3ff", "DejaVuSansMono")
        for frac, color in ((1.0, "#2f405a"), (rec.times[i] / rec.settings.steps, "#95e6ee")):
            draw.line(
                tuple(self.scale * v for v in (60, 636, 60 + 1160 * frac, 636)),
                fill=color,
                width=max(1, round(self.scale * 2)),
            )
        return image


def render(root, output, width=1280, fps=30, seconds=14, chronology=False, figures_only=False):
    rec = Recording.read(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    plate(rec, output)
    np.savez_compressed(
        output / "growth-source.npz",
        snapshots=rec.states,
        snapshot_times=rec.times,
        gaps=rec.gaps,
        deposits=rec.deposits,
    )
    cfg = rec.settings
    details = (
        f" Seed {cfg.seed}; {cfg.transport_scheme} transport; amplitude {cfg.amplitude_V:g} V, "
        f"offset {cfg.offset_V:g} V, period {cfg.period_steps:g} model steps, "
        f"duty cycle {cfg.duty_cycle:.2%}. A–D: exact archived geometry. E–F: "
        "last observed values held between snapshots. Gap: minimum Manhattan distance "
        "between conductor networks minus one. The electrodes are fixed. "
    )
    outcome = (
        f"First contact at step {rec.times[-1]:g}."
        if rec.gaps[-1] == 0
        else f"No contact by step {rec.times[-1]:g} (right-censored)."
    )
    (output / "caption.txt").write_text(CAPTION + details + outcome + "\n", encoding="utf-8")
    meta = {
        "run_id": Path(root).name,
        "campaign_id": Path(root).parent.name,
        "source": rec.hashes,
        "config": asdict(cfg),
        "solver": rec.provenance,
        "renderer": runtime_provenance(),
        "model": "2D direct wire",
        "outcome": outcome,
        "figure_indices": frame_map(rec.times, 4).tolist(),
    }
    if not figures_only:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install FFmpeg with libx264 or use --figures-only")
        scene = Scene(rec, width)
        mode = "chronology" if chronology else "growth"
        name = f"{mode}.mp4"
        indices = frame_map(rec.times, fps * seconds)
        args = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{width}x{scene.height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output / name),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            last = None
            with proc.stdin as stream:
                for i in indices:
                    if last != i:
                        image = scene.image(i, chronology=chronology)
                        pixels = image.tobytes()
                        last = i
                    stream.write(pixels)
            if proc.wait():
                raise RuntimeError("Movie encoding failed")
        image.save(output / f"{mode}-poster.png")
        meta["video"] = {
            "name": name,
            "width": width,
            "height": scene.height,
            "fps": fps,
            "frames": len(indices),
            "source_indices": indices.tolist(),
            "distinct_snapshots_shown": len(np.unique(indices)),
            "mapping": "Linear model-time targets, latest prior or equal snapshot",
            "appearance": (
                "First observed occupancy on 2D lattice, not exact substep age"
                if chronology
                else "Illustrative relief; pale new deposits at first observed state only"
            ),
            "encoder": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        }
    meta["outputs"] = {file.name: digest(file) for file in sorted(output.iterdir())}
    save_json(meta, output / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Completed direct-wire run directory")
    parser.add_argument("output", type=Path, help="New output directory (never overwritten)")
    parser.add_argument("--width", type=int, choices=(960, 1280, 1920, 3840), default=1280)
    parser.add_argument("--fps", type=int, choices=(24, 30, 60), default=30)
    parser.add_argument("--seconds", type=int, choices=range(1, 91), metavar="1–90", default=14)
    parser.add_argument("--chronology", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
