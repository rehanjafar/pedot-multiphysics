"""Run the prespecified, qualitative signed-offset mechanism check."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import check_output

import numpy as np
from run_reference_panel import write_atomic

from pedot_sim.dendrites import load_dendrite_config, simulate_dendrites


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    default = load_dendrite_config("configs/example_dendrites.json")
    offsets = (-1.0, -0.6, -0.4, -0.2, -0.1, 0.1, 0.2, 0.4, 0.6, 1.0)
    for offset in offsets:
        for seed in range(8731, 8737):
            path = args.output / f"{offset:+.1f}_{seed}.json"
            config = replace(default, offset_V=offset, seed=seed)
            provenance = {"git_commit": source, "configuration": asdict(config)}
            if path.exists():
                import json

                row = json.loads(path.read_text())
                if any(row.get(key) != value for key, value in provenance.items()):
                    raise ValueError(f"Checkpoint provenance mismatch: {path}")
                continue
            try:
                result = simulate_dendrites(config)
            except Exception as exc:
                write_atomic(path, {**provenance, "status": "failed", "error": repr(exc)})
                print(f"{offset:+.1f} {seed}: failed", flush=True)
                continue
            counts = result["metrics"]
            left, right = counts["left_deposited_cells"], counts["right_deposited_cells"]
            imbalance = (left - right) / (left + right) if left + right else 0.0
            row = {
                **provenance,
                "status": "complete",
                "signed_imbalance": imbalance,
                "concordant": bool(np.sign(imbalance) == np.sign(offset)),
                "metrics": counts,
            }
            write_atomic(path, row)
            print(f"{offset:+.1f} {seed}: complete", flush=True)


if __name__ == "__main__":
    main()
