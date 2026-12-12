"""Recorded volumetric forcing, transport, kinetics and controlled comparisons."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .growth_film import digest, font, frame_map
from .utils_io import runtime_provenance, save_json
from .volume_film import read_volume

TITLES = {
    "potential": "Potential landscape",
    "field": "Field direction",
    "mobile": "Mobile aggregates",
    "phase": "Polarity and deposition",
    "sections": "Intersecting sections",
    "amplitude": "Driving amplitude",
    "inventory": "Aggregate inventory",
    "diversity": "Seed sensitivity",
}
VARY = {"amplitude": "amplitude_V", "inventory": "n_particles", "diversity": "seed"}
POLAR = ("potential", "field", "phase")
PALETTE = ("#111f32", "#3279df", "#986ad9", "#e6b55e")


def field_xy(v):
    """In Cartesian array coordinates, before conversion to screen pixels."""
    gy, gx = np.gradient(v, axis=(-2, -1))
    return -gx, -gy


def potential_rgb(voltage, limit):
    unit = np.asarray(voltage) / max(limit, np.finfo(float).tiny)
    low = np.array([62, 130, 242])
    mid = np.array([14, 23, 39])
    high = np.array([245, 171, 75])
    return np.rint(
        mid + np.abs(unit[..., None]) * (np.where(unit[..., None] < 0, low, high) - mid)
    ).astype(np.uint8)


class Data:
    def __init__(self, root):
        self.meta, self.t, self.a, self.gap = read_volume(root)
        self.c = self.meta["config"]
        self.z = self.c["nz"] // 2
        self.y = self.c["ny"] // 2
        if min(self.c["nx"], self.c["ny"]) < 2:
            raise ValueError("Planar fields require at least two cells on each axis")
        with np.load(Path(root) / "states.npz", allow_pickle=False) as archive:
            self.field_t = archive["field_time"]
            self.drive = archive["drive_V"]
            self.v = archive["potential_V"]
            self.m = archive["mobile"]
        if (
            self.v.shape != self.a[:-1].shape
            or self.field_t.shape != self.t[:-1].shape
            or self.drive.shape != self.field_t.shape
            or not np.isfinite(self.v).all()
            or not np.isfinite(self.drive).all()
            or not np.array_equal(self.field_t, (self.t[1:] + self.t[:-1]) / 2)
        ):
            raise ValueError("Inconsistent pre-attachment samples")
        self.limit = abs(self.c["offset_V"]) + self.c["amplitude_V"]
        if (np.abs(self.v) > self.limit + 1e-8).any():
            raise ValueError("Potential outside the declared voltage range")
        for volts, owner, bias in zip(self.v, self.a[:-1], self.drive, strict=True):
            if not (
                np.allclose(volts[owner == 1], bias, atol=1e-10, rtol=0)
                and np.allclose(volts[owner == 2], 0, atol=1e-10, rtol=0)
            ):
                raise ValueError("Potential does not match saved conductor labels")
        self.count = np.stack(
            [np.count_nonzero((self.a == k) & (self.a[0] == 0), axis=(1, 2, 3)) for k in (1, 2)]
        )
        self.ex, self.ey = field_xy(self.v[:, self.z])


def validate_pair(a, b, mode):
    if {key for key in set(a.c) | set(b.c) if a.c.get(key) != b.c.get(key)} != {VARY[mode]}:
        raise ValueError("Comparison must differ in exactly the declared factor")
    if not np.array_equal(a.t, b.t):
        raise ValueError("Comparison needs matched recorded time grids")


class Canvas:
    """Fixed 1280 × 720 scientific layout, with a shared lower-left lattice origin."""

    def __init__(self, mode, data, i):
        self.im = Image.new("RGB", (1280, 720), "#070c15")
        self.d = ImageDraw.Draw(self.im)
        self.mode = mode
        self.text(50, 45, "PEDOT    /    3D LATTICE", 15, "#9edcea")
        self.text(50, 85, TITLES[mode], 35, "#f1f4fd", "DejaVuSerif")
        a = data[0]
        t = a.field_t[i] if mode in POLAR else a.t[i]
        self.text(
            1230,
            50,
            ("Field midpoint" if mode in POLAR else "Model step") + f"   {t:g}",
            21,
            "#f6f7fd",
            "DejaVuSansMono",
            "rm",
        )
        self.text(
            1230,
            86,
            f"Seed {a.c['seed']}" if mode != "diversity" else "Matched driving conditions",
            16,
            "#a7bed7",
            anchor="rm",
        )
        for length, color in ((1.0, "#334157"), (t / a.c["steps"], "#72cdda")):
            self.d.line((50, 629, 50 + 1180 * length, 629), fill=color, width=2)
        if mode in VARY:
            for j, b in enumerate(data):
                x = 50 + 610 * j
                self.section(b, i, x, 167, 560, 368)
                label = {
                    "amplitude": f"{b.c['amplitude_V']:g} V amplitude",
                    "inventory": f"{b.c['n_particles']} initial aggregates",
                    "diversity": f"Seed {b.c['seed']}",
                }[mode]
                self.text(x, 139, label, 18)
                self.text(
                    x,
                    564,
                    f"{b.count[:, i].sum()} deposits   /   3D gap: {b.gap[i]} "
                    + ("cell" if b.gap[i] == 1 else "cells"),
                    17,
                )
            note = (
                f"Matched z = {a.z} sections. Counts and gaps cover "
                "the entire volume. Illustrative pair, not an effect estimate."
            )
        elif mode == "sections":
            self.section(a, i, 50, 170, 560, 390)
            self.section(a, i, 660, 170, 560, 390, xz=True)
            self.text(50, 143, f"XY plane   /   z = {a.z}", 19)
            self.text(660, 143, f"XZ plane   /   y = {a.y}", 19)
            note = (
                "Cyan lines: common x-axis transect. Both sections "
                "show one recorded volume, not a projection."
            )
        elif mode == "phase":
            self.phase(a, i)
            note = (
                "Voltage applies over each interval. Deposit counts "
                "are shown at interval start, before attachment."
            )
        else:
            self.section(a, i, 50, 145, 692, 450)
            self.text(800, 175, f"XY plane at z = {a.z}", 22)
            if mode == "mobile":
                self.text(800, 250, f"{int(a.m[i].sum())} mobile in volume", 21)
                self.text(800, 300, f"{int(a.m[i, a.z].sum())} in this slice", 21)
                self.text(800, 380, "Cyan dots: mobile voxels", 18, "#8de7ef")
                self.text(800, 423, "Gold: wires", 17, "#e6b55e")
                self.text(800, 464, "Blue / violet: attached material", 17)
                note = (
                    "Dots are occupied sites, not tracked identities. Changes "
                    "can include motion into and out of this plane."
                )
            else:
                self.text(800, 232, f"Drive   {a.drive[i]:+g} V", 21)
                self.text(800, 280, f"Geometry at step {a.t[i]:g}", 18)
                if mode == "potential":
                    rgb = potential_rgb(np.linspace(-a.limit, a.limit, 380), a.limit)
                    self.im.paste(Image.fromarray(rgb[None, :, :]).resize((380, 26)), (800, 356))
                    for n in (-1, 0, 1):
                        self.text(990 + 190 * n, 410, f"{a.limit * n:g} V", 17, anchor="mm")
                    self.text(800, 478, "White outlines: conductors", 17)
                    note = (
                        "Fixed voltage scale. Pre-attachment state only. Neither "
                        "color nor height represents polymer thickness."
                    )
                else:
                    self.text(800, 354, "E = −∇V", 29, "#8de7ef", "DejaVuSerif")
                    self.text(800, 420, "Equal-length arrows: XY direction", 17)
                    self.text(800, 460, "Only fluid sites are sampled.", 17)
                    self.text(800, 500, "Out-of-plane component omitted.", 17)
                    note = (
                        "Field at the interval midpoint, not particle velocity. "
                        "Arrows show direction only, not magnitude."
                    )
        self.text(50, 670, note, 16, "#b0c3dc")

    def text(self, x, y, msg, size=17, color="#e8f0fb", face="DejaVuSans", anchor="lm"):
        self.d.text((x, y), msg, fill=color, font=font(size, face), anchor=anchor)

    def section(self, a, i, x0, y0, width, height, xz=False):
        state = a.a[i, :, a.y, :] if xz else a.a[i, a.z]
        wire = a.a[0, :, a.y, :] if xz else a.a[0, a.z]
        ny, nx = state.shape
        s = min(width // nx, height // ny)
        if s < 4:
            raise ValueError("Lattice too dense for the section layout")
        left = x0 + (width - nx * s) // 2
        bottom = y0 + (height + ny * s) // 2
        if self.mode == "potential":
            colors = potential_rgb(a.v[i, a.z], a.limit)
        for y, x in np.ndindex(state.shape):
            px, py = left + x * s, bottom - (y + 1) * s
            fill = PALETTE[3 if wire[y, x] else state[y, x]]
            outline = "#192d42"
            if self.mode == "potential":
                fill = tuple(colors[y, x])
                outline = "#f3f3ed" if state[y, x] else fill
            self.d.rectangle((px, py, px + s - 1, py + s - 1), fill=fill, outline=outline)
            cx, cy = px + s / 2, py + s / 2
            if self.mode == "mobile" and a.m[i, a.z, y, x]:
                r = 0.16 * s
                self.d.ellipse((cx - r, cy - r, cx + r, cy + r), fill="#91eeee")
            if self.mode == "field" and not state[y, x]:
                u, v = a.ex[i, y, x], -a.ey[i, y, x]
                norm = np.hypot(u, v)
                if norm > 1e-12:
                    u, v = 0.30 * s * u / norm, 0.30 * s * v / norm
                    self.d.line((cx - u, cy - v, cx + u, cy + v), fill="#86dbea", width=2)
                    self.d.polygon(
                        [
                            (cx + u, cy + v),
                            (cx + 0.35 * u + 0.38 * v, cy + 0.35 * v - 0.38 * u),
                            (cx + 0.35 * u - 0.38 * v, cy + 0.35 * v + 0.38 * u),
                        ],
                        fill="#86dbea",
                    )
        if self.mode == "sections":
            cy = bottom - ((a.z if xz else a.y) + 0.5) * s
            self.d.line((left, cy, left + nx * s, cy), fill="#7ce1e6", width=2)

    def phase(self, a, i):
        x = 60 + 1120 * a.t / a.t[-1]
        cursor = 60 + 1120 * a.field_t[i] / a.t[-1]
        self.text(60, 146, f"Drive   {a.drive[i]:+g} V", 18)
        self.text(
            60,
            336,
            f"Attached at step {a.t[i]:g}    /    Driven: {a.count[0, i]} "
            f"    Grounded: {a.count[1, i]}",
            18,
        )
        self.d.line((60, 231, 1180, 231), fill="#3b4a61")
        self.d.line((60, 549, 1180, 549), fill="#3b4a61")
        self.text(60, 584, "0", 15)
        self.text(1180, 584, f"{a.t[-1]:g} model steps", 15, anchor="rm")
        self.text(1190, 179, f"+{a.limit:g} V", 14)
        self.text(1190, 282, f"−{a.limit:g} V", 14)
        high = max(1, int(a.count.max()))
        self.text(1190, 370, str(high), 14)
        self.text(1190, 549, "0", 14)
        for values, color in [
            (231 - 52 * a.drive / max(a.limit, 1e-12), "#e8b456"),
            (549 - 179 * a.count[0] / high, "#5296fb"),
            (549 - 179 * a.count[1] / high, "#bc9bf6"),
        ]:
            points = [
                (p, y) for j, y in enumerate(values[: i + 1]) for p in (x[j], min(x[j + 1], cursor))
            ]
            self.d.line(points, fill=color, width=4)
        self.d.line((cursor, 168, cursor, 295), fill="#c1faf4", width=2)
        self.d.line((cursor, 366, cursor, 555), fill="#c1faf4", width=2)
        self.text(862, 337, "Blue: driven   /   Violet: grounded", 16, "#b8c6df")


def render(mode, output, roots):
    if len(roots) != (2 if mode in VARY else 1):
        raise ValueError("Provide one recording or exactly two for a comparison")
    data = [Data(root) for root in roots]
    if mode in VARY:
        validate_pair(*data, mode)
    t = data[0].field_t if mode in POLAR else data[0].t
    idx = frame_map(t - t[0], 216)
    # Preserve the final observation for one second without implying a later state.
    idx = np.pad(idx, (0, 24), mode="edge")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    movie = output / (mode + ".mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1280x720",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    last = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for i in idx:
                if i != last:
                    image = Canvas(mode, data, i).im
                    pixels = image.tobytes()
                    last = i
                stream.write(pixels)
        if proc.wait():
            raise RuntimeError("Movie encoding failed")
    poster = output / (mode + ".png")
    image.save(poster)
    save_json(
        {
            "inputs": [a.meta for a in data],
            "renderer": runtime_provenance(),
            "mode": mode,
            "units": "uncalibrated 3D model steps and lattice cells",
            "times": t.tolist(),
            "source_indices": idx.tolist(),
            "fps": 24,
            "terminal_hold_extra_frames": 24,
            "sampling": "Last eligible stored observation; no interpolation.",
            "outputs": {p.name: digest(p) for p in (poster, movie)},
        },
        output / "manifest.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=tuple(TITLES))
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
