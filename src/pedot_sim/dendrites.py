"""Directly driven gold-wire dendrites: exploratory charged-aggregate lattice model.

Motivated by Kumar et al., Sci. Rep. 12, 6395 (2022), DOI
10.1038/s41598-022-10082-6. This is an independent implementation, not a
reproduction of their code or a calibration to their experiments. A walker
represents one aggregate occupying one lattice cell. Space is in cells and
elapsed time in model steps; neither is mapped to monomers or seconds.

The deposited network inherits the potential of its connected wire. Laplace's
equation is re-solved after every geometry update. Positive local metal-minus-
solution voltage enables attachment. There is no explicit counter-reaction or
interfacial impedance; charge conservation of electrochemistry is not claimed.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.ndimage import distance_transform_cdt

from .progress import SimulationCancelled

from .transport import _diffusion_operator
from .utils_io import safe_output_path, save_json, save_npz, save_csv, runtime_provenance
from .waveforms import pulsed


HOP_DIRECTIONS = np.array([[0, 1], [0, -1], [1, 0], [-1, 0]])


@dataclass
class DendriteConfig:
    nx: int = 61
    ny: int = 41
    wire_length: int = 10
    wire_width: int = 3
    n_particles: int = 500
    steps: int = 400
    integration_dt: float = 1.0  # model-time interval; further capped by waveform resolution
    period_steps: float = 40.
    amplitude_V: float = 5.
    offset_V: float = 0.
    duty_cycle: float = .5
    diffusion_cells2_per_step: float = .15
    mobility_cells2_per_V_step: float = .5
    species_charge_sign: int = -1  # effective anionic carrier; neutral EDOT is not this particle
    attachment_probability: float = .25
    activation_voltage_V: float = .02
    seed: int = 42
    snapshot_stride: int = 20
    transport_scheme: str = "exponential"

    def validate(self):
        for name in ("nx", "ny", "wire_length", "wire_width", "n_particles", "steps", "snapshot_stride"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if min(self.nx, self.ny) < 7 or 2*self.wire_length+3 >= self.nx:
            raise ValueError("Grid must contain two separated wires and a resolved gap")
        if self.wire_width >= self.ny-2 or self.wire_width % 2 != 1:
            raise ValueError("wire_width must be odd and leave fluid above and below the wires")
        if self.n_particles > self.nx*self.ny-2*self.wire_length*self.wire_width:
            raise ValueError("Too many aggregates for available fluid cells")
        if self.nx*self.ny > 250_000 or self.steps > 1_000_000:
            raise ValueError("Requested lattice exceeds this exploratory solver's resource limits")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.species_charge_sign not in (-1, 0, 1):
            raise ValueError("species_charge_sign must be -1, 0 or 1")
        if self.transport_scheme not in ("exponential", "upwind"):
            raise ValueError("transport_scheme must be exponential or upwind")
        if not all(np.isfinite(v) for k, v in asdict(self).items() if k != "transport_scheme"):
            raise ValueError("All dendrite parameters must be finite")
        if self.integration_dt <= 0:
            raise ValueError("integration_dt must be positive")
        if self.period_steps <= 0 or self.amplitude_V < 0 or not 0 < self.duty_cycle < 1:
            raise ValueError("Invalid waveform")
        if min(self.diffusion_cells2_per_step, self.mobility_cells2_per_V_step, self.activation_voltage_V) < 0:
            raise ValueError("Transport and activation parameters must be nonnegative")
        if not 0 <= self.attachment_probability <= 1:
            raise ValueError("attachment_probability must lie in [0,1]")


def initial_electrodes(config):
    """Labels 1/2 identify conducting networks attached to driven/ground wires."""
    owner = np.zeros((config.ny, config.nx), dtype=np.int8)
    start = config.ny//2-config.wire_width//2
    owner[start:start+config.wire_width, :config.wire_length] = 1
    owner[start:start+config.wire_width, -config.wire_length:] = 2
    return owner


def solve_network_potential(owner, applied_voltage):
    """Insulating box, ideal equipotential networks: left driven, right grounded."""
    if owner.ndim != 2 or not np.isin(owner, [0, 1, 2]).all() or not all(np.any(owner==i) for i in (1,2)):
        raise ValueError("Potential solve requires two valid conductor networks")
    if not np.isfinite(applied_voltage):
        raise ValueError("Applied voltage must be finite")
    if ((owner[:, 1:]*owner[:, :-1]==2).any() or (owner[1:, :]*owner[:-1, :]==2).any()):
        raise ValueError("Cannot solve an ideal short between driven and grounded networks")
    boundary = np.where(owner == 1, applied_voltage, 0.).astype(float)
    return _solve_insulated_box(owner > 0, boundary)


@lru_cache(maxsize=2)
def _box_operator(shape):
    """Only the enclosing lattice is static. Never cache the conductor mask."""
    return _diffusion_operator(SimpleNamespace(dx=1., dy=1.), np.ones(shape, bool))


def _solve_insulated_box(fixed, boundary):
    """Solve with given fixed voltages and no exterior faces, on a unit lattice."""
    L = _box_operator(fixed.shape)
    solid = fixed.ravel()
    free = ~solid
    potential = boundary.flatten()
    potential[free] = spsolve(L[free][:, free], -L[free][:, solid]@potential[solid])
    if not np.isfinite(potential).all():
        raise ValueError("Nonfinite dendrite potential")
    residual = float(np.max(np.abs((L@potential)[free]))) if free.any() else 0.
    if residual > 1e-8*max(1., np.abs(potential[solid]).max()):
        raise ValueError("Dendrite Laplace residual exceeds tolerance")
    return potential.reshape(fixed.shape), residual


def morphology_metrics(owner, initial, mobile_count, config, elapsed):
    deposited = (owner > 0) & (initial == 0)
    left = int(np.sum(deposited & (owner == 1)))
    right = int(np.sum(deposited & (owner == 2)))
    count = left+right
    if count+mobile_count != config.n_particles:
        raise ValueError("Aggregate inventory is not conserved")
    adjacent = ((owner[:, 1:]*owner[:, :-1] == 2).any()
                or (owner[1:, :]*owner[:-1, :] == 2).any())
    # Minimum number of intervening fluid cells along a four-neighbor path.
    # A diagonal corner contact is not conducting in this lattice model.
    gap = max(0, int(distance_transform_cdt(owner != 2, metric="taxicab")[owner == 1].min())-1)
    initial_gap = config.nx-2*config.wire_length
    return {"minimum_gap_cells":gap, "initial_gap_cells":initial_gap,
            "gap_closure_fraction":1.-gap/initial_gap,
            "attachment_fraction":count/config.n_particles,
            "inventory_error_cells":count+mobile_count-config.n_particles,
            "horizon_fraction":elapsed/config.steps,
            "deposited_cells": count, "left_deposited_cells": left,
            "right_deposited_cells": right, "mobile_aggregates": mobile_count,
            "area_asymmetry": (left-right)/count if count else None,
            "projected_coverage_fraction": count/int(np.sum(initial == 0)),
            "bridged": bool(adjacent), "elapsed_model_steps": elapsed,
            "deposited_cells_per_model_step": count/elapsed if elapsed else 0.}


def dendrite_time_grid(config):
    """Resolve every polarity transition and >=40 intervals per drive period."""
    dt = min(config.integration_dt, config.period_steps/40)
    tolerance = 32*np.finfo(float).eps*max(1, config.steps)
    if dt < config.steps / 2_000_000:
        raise ValueError("Dendrite waveform requires more than two million integration intervals")
    # Merging nearly coincident endpoints must not erase the origin or a full
    # pulse. A collapsed interval changes even the sequence of random draws.
    if (config.period_steps * config.duty_cycle <= tolerance
            or (config.period_steps <= config.steps
                and config.period_steps * (1 - config.duty_cycle) <= tolerance)):
        raise ValueError("Drive phase too short to resolve at this horizon")
    count = int(np.ceil(config.steps/dt))
    ends = np.minimum(np.arange(count+1)*dt, config.steps)
    cycles = np.arange(int(np.ceil(config.steps/config.period_steps))+1)
    jumps = np.concatenate([cycles*config.period_steps,
                            (cycles+config.duty_cycle)*config.period_steps])
    ends = np.sort(np.r_[ends, jumps[(jumps>0)&(jumps<config.steps)]])
    ends = ends[np.r_[np.diff(ends) > tolerance, True]]
    if len(ends) - 1 > 2_000_000:
        raise ValueError("Dendrite waveform requires more than two million integration intervals")
    return ends



def fitted_hop_rates(drift, diffusion):
    """One-way Scharfetter–Gummel rates for unit lattice edges.

    Drift is the signed cell-to-cell bias in model-time units and diffusion
    is the unbiased one-way hop rate. For nonzero diffusion, the paired
    positive rate q(bias) and reverse rate q(-bias) have ratio exp(bias/D).
    """
    drift = np.asarray(drift, dtype=float)
    if diffusion == 0:
        return np.maximum(drift, 0.)
    rates = np.full(drift.shape, diffusion, dtype=float)
    # Dividing finite drift by a very small D can reach infinity, which
    # correctly evaluates to the purely directed asymptote below.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        pe = drift / diffusion
        small = np.abs(pe) < 1e-4
        rates[small] += drift[small] * (.5 + pe[small] / 12.)
        positive, negative = pe >= 1e-4, pe <= -1e-4
        rates[positive] = drift[positive] / -np.expm1(-pe[positive])
        rates[negative] = (-drift[negative] * np.exp(pe[negative])
                           / -np.expm1(pe[negative]))
    rates[~np.isfinite(drift)] = np.nan
    return rates


def network_hop_rates(potential, config):
    """Rates in +x, -x, +y, -y order, with no flux through the exterior."""
    potential = np.asarray(potential, dtype=float)
    diffusion = config.diffusion_cells2_per_step
    rates = np.empty((*potential.shape, len(HOP_DIRECTIONS)))
    for k, (dy, dx) in enumerate(HOP_DIRECTIONS):
        dest = np.roll(potential, (-dy, -dx), (0, 1))
        drift = -config.species_charge_sign * config.mobility_cells2_per_V_step * (dest-potential)
        rates[:, :, k] = (fitted_hop_rates(drift, diffusion)
                          if config.transport_scheme == "exponential"
                          else diffusion + np.maximum(drift, 0.))
        if dx == 1:
            rates[:, -1, k] = 0.
        elif dx == -1:
            rates[:, 0, k] = 0.
        elif dy == 1:
            rates[-1, :, k] = 0.
        else:
            rates[0, :, k] = 0.
    return rates


def read_dendrite_parameters(path):
    """Preserve the original upwind scheme for legacy JSON with no explicit scheme."""
    payload = json.loads(Path(path).read_text())
    payload.setdefault("transport_scheme", "upwind")
    return payload


def simulate_dendrites(config: DendriteConfig, *, observer=None, control=None):
    """Stochastic, exclusion-lattice drift/diffusion with irreversible attachment.

    Hops use exponentially fitted edge rates (or legacy upwind), subcycled
    so total move probability <=0.8. Failed hops reflect at walls, conductors and
    other aggregates. Attachment is tested each integration interval with a
    time-scaled hazard. Stop at first bridge: the ideal short has no solution.
    """
    config.validate()
    rng = np.random.default_rng(config.seed)
    owner = initial_electrodes(config)
    initial = owner.copy()
    cells = rng.choice(np.flatnonzero(owner == 0), config.n_particles, replace=False)
    positions = np.column_stack(np.unravel_index(cells, owner.shape))
    alive = np.ones(config.n_particles, bool)
    occupied = np.zeros(owner.shape, bool)
    occupied[positions[:, 0], positions[:, 1]] = True
    snapshots, snapshot_times, records = [owner.copy()], [0.], []
    unit, residual = solve_network_potential(owner, 1.)
    max_residual = 0.
    dirty = False
    endpoints = dendrite_time_grid(config)
    def emit_state(kind, index, elapsed, field, field_owner, field_time, applied, metrics):
        if observer is None:
            return
        observer({"kind":kind, "model":"direct_wire_2d", "time":float(elapsed),
            "interval_index":index, "total_intervals":len(endpoints)-1,
            "planned_horizon":float(config.steps), "time_unit":"model_step",
            "spatial_unit":"lattice_cell", "owner":owner.copy(),
            "initial_owner":initial.copy(), "mobile_positions":positions[alive].copy(),
            "potential_V":field.copy(), "potential_owner":field_owner.copy(),
            "potential_time":float(field_time), "applied_voltage_V":float(applied),
            "max_laplace_residual":max_residual, "metrics":dict(metrics)})

    if control is not None:
        control.checkpoint()
    initial_voltage = float(pulsed(0., config.offset_V, config.amplitude_V,
                                    1/config.period_steps, config.duty_cycle))
    max_residual = residual*abs(initial_voltage)
    emit_state("initial", 0, 0., unit*initial_voltage, owner, 0., initial_voltage,
               morphology_metrics(owner, initial, int(alive.sum()), config, 0.))
    for step, (time, end) in enumerate(zip(endpoints[:-1], endpoints[1:])):
        if control is not None:
            control.checkpoint()
        dt = float(end-time)
        if dirty:
            unit, residual = solve_network_potential(owner, 1.)
        voltage = float(pulsed((time+end)/2, config.offset_V, config.amplitude_V,
                               1/config.period_steps, config.duty_cycle))
        V = unit*voltage
        potential_owner = owner.copy()
        potential_time = float((time+end)/2)
        max_residual = max(max_residual, residual*abs(voltage))
        rates = network_hop_rates(V, config)
        move_budget = dt * np.max(rates.sum(axis=2)) / .8
        if not np.isfinite(move_budget):
            raise ValueError("Nonfinite transport rates; reduce mobility or voltage")
        substeps = max(1, int(np.ceil(move_budget)))
        if substeps > 10000:
            raise ValueError("Transport rates require excessive subcycling; reduce mobility or voltage")
        hop_cdf = np.cumsum(rates, axis=2) * dt / substeps
        for _ in range(substeps):
            if control is not None:
                control.checkpoint()
            for i in rng.permutation(np.flatnonzero(alive)):
                y, x = positions[i]
                k = int(np.searchsorted(hop_cdf[y, x], rng.random()))
                if k == 4:
                    continue
                yy, xx = positions[i]+HOP_DIRECTIONS[k]
                if 0 <= yy < config.ny and 0 <= xx < config.nx and owner[yy, xx] == 0 and not occupied[yy, xx]:
                    occupied[y, x] = False
                    occupied[yy, xx] = True
                    positions[i] = yy, xx
        # All attachment decisions use the pre-update geometry and potential.
        probability = (1. if config.attachment_probability==1 else
                       -np.expm1(dt*np.log1p(-config.attachment_probability)))
        additions = []
        for i in rng.permutation(np.flatnonzero(alive)):
            y, x = positions[i]
            candidates = []
            for dy, dx in HOP_DIRECTIONS:
                yy, xx = y+dy, x+dx
                if 0 <= yy < config.ny and 0 <= xx < config.nx and owner[yy, xx]:
                    label = int(owner[yy, xx])
                    metal = voltage if label == 1 else 0.
                    if metal-V[y, x] > config.activation_voltage_V:
                        candidates.append((metal-V[y, x], label))
            if candidates and rng.random() < probability:
                additions.append((i, max(candidates)[1]))
        dirty = bool(additions)
        for i, label in additions:
            y, x = positions[i]
            owner[y, x] = label
            occupied[y, x] = False
            alive[i] = False
        metrics = morphology_metrics(owner, initial, int(alive.sum()), config, float(end))
        records.append({"step": float(end), "integration_step": step+1, "applied_voltage_V": voltage, **metrics})
        if int(end/config.snapshot_stride)>int(time/config.snapshot_stride) or metrics["bridged"]:
            snapshots.append(owner.copy())
            snapshot_times.append(float(end))
        emit_state("final" if metrics["bridged"] or step==len(endpoints)-2 else "step",
                   step+1, end, V, potential_owner, potential_time, voltage, metrics)
        if metrics["bridged"]:
            break
    if snapshot_times[-1] != metrics["elapsed_model_steps"]:
        snapshots.append(owner.copy())
        snapshot_times.append(metrics["elapsed_model_steps"])
    # Do not solve a shorted geometry. The last solved potential is explicitly pre-update.
    return {"owner": owner, "initial_owner": initial, "mobile_positions": positions[alive],
            "potential_V": V, "potential_owner": potential_owner, "potential_time": potential_time,
            "snapshots": np.asarray(snapshots), "snapshot_times": np.array(snapshot_times), "records": records, "metrics": metrics,
            "max_laplace_residual": max_residual}


def run_dendrite(config, run_id, output_base, campaign_id="dendrites", *, observer=None, control=None):
    """Save a reproducible morphology experiment, with units and calibration limits."""
    import pandas as pd
    config.validate()
    run_dir = safe_output_path(output_base, "dendrites", campaign_id, run_id)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    save_json(asdict(config), run_dir/"params.json")
    try:
        save_json({"status":"running", "provenance":runtime_provenance()}, run_dir/"metadata.json")
        result = simulate_dendrites(config, observer=observer, control=control)
        if control is not None:
            control.checkpoint()
        if observer is not None:
            observer({"kind":"finalizing"})
        save_npz({key: result[key] for key in ("owner", "initial_owner", "mobile_positions", "snapshots", "snapshot_times", "potential_V", "potential_owner", "potential_time")}, run_dir/"morphology.npz")
        save_csv(pd.DataFrame(result["records"]), run_dir/"timeseries.csv")
        save_json(result["metrics"], run_dir/"metrics.json")
        save_json({"provenance": runtime_provenance(), "status": "completed", "max_laplace_residual": result["max_laplace_residual"],
                   "spatial_unit": "lattice_cell", "time_unit": "model_step",
                   "experimental_validation": "not_established", "seed": config.seed,
                   "transport_scheme": config.transport_scheme,
                   "source": "https://doi.org/10.1038/s41598-022-10082-6",
                   "limitations": ["No mapping to physical length, time, concentration, yield or energy.",
                       "Ideal conducting deposits; no interfacial impedance or explicit counter-reaction.",
                       "Aggregate attachment is phenomenological; no molecular polymerization or dopant model.",
                       "Growth stops at first contact; no electrical solution is claimed after bridging."]}, run_dir/"metadata.json")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
        ax.imshow(result["owner"], origin="lower", cmap=ListedColormap(["white", "#b35b19", "#225e9c"]), vmin=0, vmax=2)
        points = result["mobile_positions"]
        if len(points):
            ax.scatter(points[:, 1], points[:, 0], s=2, c="#aaaaaa", label="Mobile aggregates")
        ax.set(xlabel="x [lattice cells]", ylabel="y [lattice cells]",
               title="Directly driven wire growth — uncalibrated aggregate model")
        fig.savefig(run_dir/"morphology.png", dpi=180)
        plt.close(fig)
        from .research_figures import dendrite_figures
        dendrite_figures(result, config, run_dir)
        return {"run_dir": str(run_dir), **result["metrics"]}
    except SimulationCancelled as exc:
        save_json({"status":"cancelled", "error":str(exc), "provenance":runtime_provenance()}, run_dir/"metadata.json")
        raise
    except Exception as exc:
        save_json({"status": "failed", "error": str(exc)}, run_dir/"metadata.json")
        raise


def load_dendrite_config(path):
    config = DendriteConfig(**read_dendrite_parameters(path))
    config.validate()
    return config


def analyze_dendrite_campaign(campaign_id, output_base):
    """Aggregate like-for-like model replicates; never convert model steps to Hz."""
    import html
    import pandas as pd
    root = safe_output_path(output_base, "dendrites", campaign_id)
    rows = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/"metadata.json").exists():
            continue
        if json.loads((directory/"metadata.json").read_text()).get("status") != "completed":
            continue
        rows.append({"run_id": directory.name,
                     **asdict(DendriteConfig()), **read_dendrite_parameters(directory/"params.json"),
                     **json.loads((directory/"metrics.json").read_text())})
    if not rows:
        raise ValueError("No completed dendrite runs")
    df = pd.DataFrame(rows)
    save_csv(df, root/"results.csv")
    conditions = [key for key in asdict(DendriteConfig()) if key != "seed"]
    duplicated = df.duplicated(conditions+["seed"], keep=False)
    if duplicated.any():
        raise ValueError("Duplicate seed/condition runs are not independent replicates")
    outcomes = ["deposited_cells", "area_asymmetry", "projected_coverage_fraction"]
    summary = df.groupby(conditions, dropna=False)[outcomes].agg(["count", "mean", "std", "min", "max"]).reset_index()
    summary.columns = ["_".join(col).strip("_") for col in summary.columns]
    save_csv(summary, root/"descriptive_stats.csv")
    from .dendrite_batch import summarize_bridging
    bridging = summarize_bridging(df, conditions)
    save_csv(bridging, root/"bridging_summary.csv")
    save_json({"status": "exploratory", "n_runs": len(df),
               "interpretation": "Dispersion across random seeds measures this model's stochastic variability, not experimental uncertainty.",
               "bridging": "Compare completion time only with the bridged flag: unbridged runs are right-censored at their stopping step.",
               "units": "Lattice cells, model steps and applied volts. No calibrated manufacturing recommendation."}, root/"analysis_decisions.json")
    report = ("<!doctype html><meta charset='utf-8'><title>Direct-wire dendrite campaign</title>"
              "<h1>Directly driven wire dendrites: "+html.escape(campaign_id)+"</h1>"
              "<p>Exploratory aggregate model. No experimental validation or physical length/time calibration. "
              "Seed-to-seed variability is model variability. Unbridged runs have censored completion times.</p>"
              "<h2>All outcomes and parameters</h2>"+df.to_html(index=False, escape=True)+
              "<h2>Like-for-like replicate summaries</h2>"+summary.to_html(index=False, escape=True)+
              "<h2>Bridging probability and censored time</h2>"+bridging.to_html(index=False, escape=True))
    for run in df.run_id:
        report += '<figure><img width="650" src="'+html.escape(run, quote=True)+'/morphology.png"><figcaption>'+html.escape(run)+'</figcaption></figure>'
    from .research_figures import ensemble_figures
    ensemble_figures(df, bridging, conditions, root)
    report += '<p><a href="views/index.html">Purposeful figures and uncertainty views</a></p>'
    (root/"report.html").write_text(report, encoding="utf-8")
    return root/"report.html"
