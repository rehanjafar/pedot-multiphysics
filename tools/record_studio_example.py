"""Regenerate the small, read-only first-launch example from the actual solver."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from pedot_sim import dendrites
from pedot_sim.live import encode_json


def build_example():
    config = dendrites.DendriteConfig(
        nx=21, ny=15, wire_length=4, n_particles=90, steps=80, snapshot_stride=8, seed=42
    )
    history, samples = [], []

    def record(snapshot):
        row = {
            key: snapshot[key]
            for key in ("time", "interval_index", "total_intervals", "applied_voltage_V",
                        "potential_time", "max_laplace_residual")
        }
        history.append({**row, **snapshot["metrics"]})
        if snapshot["kind"] in ("initial", "final") or snapshot["interval_index"] % 8 == 0:
            samples.append({**snapshot, "frame_index": len(samples)})

    result = dendrites.simulate_dendrites(config, observer=record)
    return {
        "config": asdict(config),
        "history": history,
        "samples": samples,
        "frame_stride": 8,
        "termination_reason": "bridged" if result["metrics"]["bridged"] else "horizon",
        "provenance": {
            "solver_sha256": sha256(Path(dendrites.__file__).read_bytes()).hexdigest(),
            "packages": {name: version(name) for name in ("numpy", "scipy")},
            "reproduce": "python tools/record_studio_example.py",
        },
    }


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "src/pedot_sim/web/example.json"
    target.write_bytes(encode_json(build_example()) + b"\n")
