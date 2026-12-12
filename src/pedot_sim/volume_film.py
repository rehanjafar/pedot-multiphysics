"""Orthographic growth animation from direct-wire-volume-v1 recordings."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_cdt

from .growth_film import digest, font, frame_map
from .utils_io import load_json, runtime_provenance, save_json


def read_volume(root):
    """Check material, gap and first contact using the 3D lattice, not its projection."""
    root = Path(root)
    meta = load_json(root / "manifest.json")
    archive = root / "states.npz"
    if (
        meta["schema"] != "direct-wire-volume-v1"
        or meta["axes"] != "time,z,y,x"
        or meta["sha256"] != digest(archive)
    ):
        raise ValueError("Unexpected schema, axes or archive hash")
    cfg = meta["config"]
    with np.load(archive, allow_pickle=False) as arrays:
        time, states, mobile, gaps = (arrays[k] for k in ("time", "owner", "mobile", "gap"))
    dims = tuple(cfg[k] for k in ("nz", "ny", "nx"))
    if (
        time.ndim != 1
        or len(time) < 2
        or time[0] != 0
        or not np.isfinite(time).all()
        or (np.diff(time) <= 0).any()
        or time[-1] != meta["elapsed"]
        or states.shape != (len(time), *dims)
        or mobile.shape != states.shape
        or gaps.shape != time.shape
        or not np.isin(states, (0, 1, 2)).all()
        or not np.isin(mobile, (0, 1)).all()
        or np.any(mobile & (states != 0))
    ):
        raise ValueError("Inconsistent 3D recording")
    previous = states[0]
    gold = np.count_nonzero(previous)
    for i, state in enumerate(states):
        if np.any((previous != 0) & (state != previous)) or not all(
            (state == n).any() for n in (1, 2)
        ):
            raise ValueError("Invalid conductor history")
        if np.count_nonzero(state) - gold + np.count_nonzero(mobile[i]) != cfg["n_particles"]:
            raise ValueError("Non-conserved aggregate inventory")
        gap = int(distance_transform_cdt(state != 2, metric="taxicab")[state == 1].min()) - 1
        if gap != gaps[i] or (not gap and i != len(states) - 1):
            raise ValueError("Invalid gap or post-contact state")
        previous = state
    if (
        meta["minimum_gap_cells"] != gaps[-1]
        or meta["deposited_voxels"] != np.count_nonzero(states[-1]) - gold
        or meta["contact_time"] != (time[-1] if not gaps[-1] else None)
        or meta["termination"] != ("first face contact" if not gaps[-1] else "horizon")
        or (gaps[-1] and time[-1] != cfg["steps"])
    ):
        raise ValueError("Inconsistent 3D termination")
    return meta, time, states, gaps


def camera(progress):
    """Screen right, down and towards the observer. Eased arc, not a spinning model."""
    az = np.deg2rad(-21 * np.cos(progress * np.pi))
    el = np.deg2rad(22 + 8 * np.sin(progress * np.pi) ** 2)
    forward = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    right = np.array([np.cos(az), np.sin(az), 0])
    return np.stack([right, np.cross(right, forward), forward])


def facets(state, wires):
    """Exterior unit faces; occlusion weights depend only on occupied neighbors."""
    padded = np.pad(state, 1)
    cells = np.argwhere(state)
    materials = np.where(wires, 0, state)[tuple(cells.T)]
    quads = []
    for normal in np.concatenate((np.eye(3, dtype=int), -np.eye(3, dtype=int))):
        outside = cells + normal[::-1] + 1
        visible = padded[tuple(outside.T)] == 0
        u, v = np.eye(3, dtype=int)[normal == 0]
        corners = np.array([-u - v, u - v, u + v, -u + v]) * 0.5
        xyz = cells[visible, ::-1] + (1 - np.array(state.shape[::-1])) * 0.5
        faces = xyz[:, None, :] + normal * 0.5 + corners
        ambient = np.zeros(len(xyz))
        for tangent in (u, v, -u, -v):
            ambient += padded[tuple((outside[visible] + tangent[::-1]).T)] > 0
        quads.append((faces, np.tile(normal, (len(faces), 1)), materials[visible], ambient))
    return tuple(np.concatenate(data) for data in zip(*quads, strict=True))


class Orbit:
    def __init__(self, root, width):
        self.meta, self.times, self.states, self.gaps = read_volume(root)
        self.width = width
        self.height = width * 9 // 16
        self.factor = width / 1280
        self.last_index = None
        self.dims = np.array(self.states.shape[1:][::-1])
        basis = np.abs(np.array([camera(t) for t in np.linspace(0, 1, 121)]))
        w, h, _ = np.max(basis @ self.dims, axis=0)
        self.zoom = min(0.88 * width / w, 0.65 * self.height / h)
        y, x = np.indices((self.height, width), dtype=np.float32)
        center = np.exp(-((x / width - 0.45) ** 2 * 4 + (y / self.height - 0.46) ** 2 * 8))
        bg = np.array([4, 7, 14]) + center[..., None] * np.array([11, 18, 29])
        self.sky = Image.fromarray(bg.astype(np.uint8))
        self.gold = np.count_nonzero(self.states[0])

    def image(self, i, progress):
        if self.last_index != i:
            self.faces = facets(self.states[i], self.states[0])
            self.last_index = i
        vertices, normals, materials, occlusion = self.faces
        basis = camera(progress)
        front = (normals @ basis[2]) > 1e-8
        proj = vertices[front] @ basis.T
        w, h = self.width, self.height
        screen = np.rint(2 * (proj[:, :, :2] * self.zoom + [w * 0.50, h * 0.49])).astype(int)
        depth = proj[:, :, 2].mean(axis=1)
        colors = np.array([[224, 163, 75], [50, 110, 218], [105, 87, 195]])[materials[front]]
        normals = normals[front]
        # Artistic shading of visible faces; this is not simulated electrical potential.
        brightness = (
            0.72
            + 0.47 * normals[:, 2]
            + 0.06 * normals[:, 0]
            - 0.11 * occlusion[front]
            + 0.025 * depth
        )
        highlight = np.exp(-(((screen[:, :, 0].mean(axis=1) / (2 * w) - 0.28) / 0.12) ** 2))
        colors = colors * brightness[:, None] + (highlight * 32)[:, None]
        colors = np.clip(colors, 8, 248).astype(int)
        edges = np.minimum(colors * 1.17 + [10, 14, 20], 255).astype(int)
        # Work in a 2x anti-aliased layer with the same camera for every material.
        layer = Image.new("RGBA", (w * 2, h * 2))
        pen = ImageDraw.Draw(layer)
        # Cells along one ray advance monotonically in each signed coordinate.
        # Sorting by cell centres therefore orders even grazing, overlapping faces.
        cell_depth = depth - 0.5 * (normals @ basis[2])
        for j in np.argsort(cell_depth, kind="stable"):
            pts = screen[j].flatten().tolist()
            pen.polygon(pts, fill=tuple(colors[j]), outline=tuple(edges[j]), width=2)
        image = self.sky.copy()
        image.paste(
            layer.resize((w, h), Image.Resampling.LANCZOS),
            (0, 0),
            layer.getchannel("A").resize((w, h), Image.Resampling.LANCZOS),
        )
        draw = ImageDraw.Draw(image)
        scale = self.factor

        def text(x, y, msg, size, color="#ebf2fc", face="DejaVuSans", anchor="lm"):
            draw.text(
                (x * scale, y * scale),
                msg,
                fill=color,
                font=font(round(size * scale), face),
                anchor=anchor,
            )

        cfg = self.meta["config"]
        text(55, 46, "PEDOT    /    VOLUMETRIC GROWTH", 15, "#97d9ed")
        text(55, 87, "Opposing fronts", 34, "#f9f7f3", "DejaVuSerif")
        text(
            1225,
            48,
            f"{cfg['nx']} × {cfg['ny']} × {cfg['nz']} cells    /    Seed {cfg['seed']}",
            17,
            anchor="rm",
        )
        text(
            1225,
            82,
            f"{cfg['amplitude_V']:g} V amplitude    ·    {cfg['period_steps']:g} step period"
            f"    ·    {cfg['duty_cycle']:.0%} duty",
            16,
            "#a6bbd3",
            anchor="rm",
        )
        text(55, 602, f"Step  {self.times[i]:g}", 21, face="DejaVuSansMono")
        text(
            454,
            602,
            f"Deposits  {np.count_nonzero(self.states[i]) - self.gold}",
            21,
            face="DejaVuSansMono",
        )
        text(
            1225,
            602,
            f"Gap  {self.gaps[i]} cell" + ("s" if self.gaps[i] != 1 else "")
            if self.gaps[i]
            else "First face contact",
            21,
            face="DejaVuSansMono",
            anchor="rm",
        )
        for frac, color in ((1.0, "#32425c"), (self.times[i] / cfg["steps"], "#9bdfed")):
            draw.line(
                [55 * scale, 638 * scale, (55 + 1170 * frac) * scale, 638 * scale],
                fill=color,
                width=2,
            )
        text(55, 674, "3D simulation   /   Uncalibrated lattice model", 15, "#a6bbd3")
        text(
            1225,
            674,
            "Blue: driven    /    Violet: grounded    /    Gold: wires",
            15,
            "#a6bbd3",
            anchor="rm",
        )
        return image


def contact_section(final):
    """Choose a plane containing both voxels of the first lexicographic face pair."""
    for axis in (2, 1, 0):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        pairs = np.argwhere(final[tuple(a)] * final[tuple(b)] == 2)
        if len(pairs):
            lo = pairs[0]
            hi = lo.copy()
            hi[axis] += 1
            normal = 0 if axis else 1
            return normal, lo[normal], np.delete(lo, normal), np.delete(hi, normal)
    raise ValueError("No verified face contact for a contact section")


class Contact(Orbit):
    """A retrospective section through one actual first-contact pair."""

    def __init__(self, root, width):
        super().__init__(root, width)
        self.section = contact_section(self.states[-1])

    def image(self, i, progress):
        axis, j, lo, hi = self.section
        state = np.take(self.states[i], j, axis=axis)
        wires = np.take(self.states[0], j, axis=axis)
        h, w = state.shape
        size = int(min(0.57 * self.height / h, 0.61 * self.width / w))
        if size < 2:
            raise ValueError("Section too dense for selected output")
        image = self.sky.copy()
        d = ImageDraw.Draw(image)
        scale = self.factor
        x0 = round(60 * scale)
        y0 = round((self.height + h * size) / 2)

        def label(x, y, text, sz=17, color="#d0dded", face="DejaVuSans"):
            d.text(
                (round(scale * x), round(scale * y)),
                text,
                fill=color,
                font=font(round(sz * scale), face),
                anchor="lm",
            )

        label(60, 51, "PEDOT   /   RETROSPECTIVE SECTION", 15, "#97d9ed")
        label(60, 93, "First face contact", 35, "#f8f7f3", "DejaVuSerif")
        label(855, 91, f"Exploratory run   /   Seed {self.meta['config']['seed']}", 18)
        for row, col in np.ndindex(state.shape):
            kind = state[row, col]
            color = "#dfaa55" if wires[row, col] else ("#112034", "#396dcd", "#9265d9")[kind]
            x, y = x0 + col * size, y0 - (row + 1) * size
            d.rectangle((x, y, x + size - 1, y + size - 1), fill=color, outline="#182a40")
        if self.gaps[i] == 0:
            for row, col in (lo, hi):
                x, y = x0 + col * size, y0 - (row + 1) * size
                d.rectangle(
                    (x, y, x + size - 1, y + size - 1),
                    outline="#e4ffff",
                    width=max(2, round(3 * scale)),
                )
        label(855, 190, f"Plane  {'zy'[axis]} = {j}   /   x right, {'yz'[axis]} up")
        label(855, 260, f"Step  {self.times[i]:g}", 23, "#f6f7fd", "DejaVuSansMono")
        label(855, 310, f"3D gap  {self.gaps[i]} " + ("cell" if self.gaps[i] == 1 else "cells"), 21)
        label(
            855,
            360,
            "Contact pair outlined" if not self.gaps[i] else "No contact yet",
            21,
            "#86e0f2",
        )
        cfg = self.meta["config"]
        label(855, 449, f"{cfg['n_particles']} initial aggregates")
        label(
            855,
            482,
            f"{cfg['amplitude_V']:g} V amplitude   /   {cfg['period_steps']:g} step period",
        )
        label(855, 515, f"{cfg['offset_V']:g} V offset   /   {cfg['duty_cycle']:.0%} duty")
        label(
            60,
            627,
            "Blue: driven deposit     /     Violet: grounded deposit     /     Gold: initial wires",
            16,
        )
        label(
            60,
            672,
            "3D lattice model   /   Face adjacency, not measured conductance. "
            "The simulation stops at contact.",
            16,
            "#9db2c7",
        )
        return image


def render(root, output, width=1280, fps=24, seconds=10, contact=False):
    scene = (Contact if contact else Orbit)(root, width)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    hold = min(fps * 2, fps * seconds // 4) if contact else 0
    indices = np.pad(frame_map(scene.times, fps * seconds - hold), (0, hold), mode="edge")
    stem = "first-contact" if contact else "volume-orbit"
    movie = output / (stem + ".mp4")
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
        f"{scene.width}x{scene.height}",
        "-framerate",
        str(fps),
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
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for n, i in enumerate(indices):
                image = scene.image(i, n / (len(indices) - 1))
                stream.write(image.tobytes())
        if proc.wait():
            raise RuntimeError("Movie encoding failed")
    poster = output / (stem + ".png")
    image.save(poster)
    save_json(
        {
            "input": scene.meta,
            "renderer": runtime_provenance(),
            "video": {
                "width": width,
                "height": scene.height,
                "fps": fps,
                "frames": len(indices),
                "source_indices": indices.tolist(),
                "recorded_steps": scene.times.tolist(),
            },
            "mapping": "Last state held. No invented events.",
            "terminal_hold_extra_frames": hold,
            "section": (["zy"[scene.section[0]], int(scene.section[1])] if contact else None),
            "interpretation": "3D occupancy. Shading is illustrative. Occlusion is not contact.",
            "outputs": {p.name: digest(p) for p in (poster, movie)},
        },
        output / "manifest.json",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, choices=(960, 1280, 1920, 3840), default=1280)
    parser.add_argument("--fps", type=int, choices=(24, 30, 60), default=24)
    parser.add_argument("--seconds", type=int, choices=range(1, 91), metavar="1–90", default=10)
    parser.add_argument("--contact", action="store_true")
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
