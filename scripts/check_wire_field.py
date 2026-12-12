"""Stream diagnostics for all solved direct-wire fields to one JSON document."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

from pedot_sim.dendrites import load_dendrite_config, simulate_dendrites
from pedot_sim.network_checks import field_refinement, network_balance
from pedot_sim.utils_io import runtime_provenance


def audit_run(config):
    checks = []

    def record(state):
        balance = network_balance(
            state["potential_owner"], state["potential_V"], state["applied_voltage_V"]
        )
        checks.append({"field_time": state["potential_time"], **balance})

    started = datetime.now(timezone.utc)
    start = time.perf_counter()
    result = simulate_dendrites(config, observer=record)
    return {
        "id": f"wire-field-{config.transport_scheme}-{config.seed}",
        "configuration": asdict(config),
        "started_utc": started.isoformat(),
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": time.perf_counter() - start,
        "owner_int8_c_order_sha256": sha256(result["owner"].tobytes()).hexdigest(),
        "metrics": result["metrics"],
        "termination": "first_contact" if result["metrics"]["bridged"] else "horizon",
        "max_errors": {key: max(row[key] for row in checks) for key in (
            "terminal_imbalance_V", "max_fluid_imbalance_V", "work_identity_error_V2"
        )},
        "field_checks": checks,
    }


if __name__ == "__main__":
    path = Path("configs/example_dendrites.json")
    reference = load_dendrite_config(path)
    print(json.dumps({
        "campaign": "wire-field-verification-v1",
        "input_sha256": sha256(path.read_bytes()).hexdigest(),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": runtime_provenance(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "basis": "Unit edge conductance; terminal flux is a voltage sum, not amperes.",
        "residual_limit_V": "1e-8 * max(1, abs(voltage_V)) for the static solve",
        "refinement": field_refinement(),
        "runs": [audit_run(replace(reference, transport_scheme=scheme))
                 for scheme in ("exponential", "upwind")],
    }, indent=2, allow_nan=False))
