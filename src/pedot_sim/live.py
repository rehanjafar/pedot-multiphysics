"""Durable local simulation observation, control and replay; no alternate physics."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
from threading import Lock, RLock, Thread
import time
from datetime import datetime, timezone
from dataclasses import asdict

import numpy as np

from .dendrites import DendriteConfig, dendrite_time_grid, run_dendrite
from .progress import RunControl, SimulationCancelled
from .utils_io import runtime_provenance, save_json, safe_output_path, validate_id

TERMINAL = {"completed", "cancelled", "failed", "interrupted"}
MAX_INTERVALS, MAX_CELLS, MAX_PARTICLES, MAX_FRAMES, MAX_SESSIONS = 20000, 10000, 5000, 301, 100


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def encode_json(value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Unsupported live value {type(obj).__name__}")

    return json.dumps(value, default=convert, allow_nan=False, separators=(",", ":")).encode()


def validate_live_config(values):
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a JSON object")
    for field, value in values.items():
        if field == "transport_scheme":
            if type(value) is not str or value not in ("exponential", "upwind"):
                raise ValueError("Transport scheme must be exponential or upwind")
        elif type(value) not in (int, float):
            raise ValueError("Numeric configuration values must be numbers, not booleans or strings")
    config = DendriteConfig(**values)
    config.validate()
    if config.nx * config.ny > MAX_CELLS or config.n_particles > MAX_PARTICLES:
        raise ValueError(
            f"Live sessions allow at most {MAX_CELLS} cells and {MAX_PARTICLES} aggregates; larger runs use the batch CLI"
        )
    interval_bound = math.ceil(config.steps / min(config.integration_dt, config.period_steps / 40))
    if interval_bound > MAX_INTERVALS or len(dendrite_time_grid(config)) - 1 > MAX_INTERVALS:
        raise ValueError(f"Live sessions allow at most {MAX_INTERVALS} integration intervals")
    # The maximum principle bounds each voltage jump by the terminal difference.
    # Sum ceil(dt * rate / .8) <= number_of_intervals + horizon * rate / .8.
    rate_bound = 4 * (
        config.diffusion_cells2_per_step
        + abs(config.species_charge_sign)
        * config.mobility_cells2_per_V_step
        * (abs(config.offset_V) + config.amplitude_V)
    )
    work_bound = config.n_particles * (MAX_INTERVALS + config.steps * rate_bound / 0.8)
    if not math.isfinite(work_bound) or work_bound > 250_000_000:
        raise ValueError(
            "Requested live transport work is excessive; reduce rates, inventory or horizon"
        )
    return config


class WorkspaceLock:
    """An OS-owned lock; a stale file alone never indicates a live server."""

    def __init__(self, root):
        self.handle = (root / ".live.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self.handle.seek(0)
                self.handle.write(b"0")
                self.handle.flush()
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError("Another live server owns this output directory") from None

    def close(self):
        if self.handle.closed:
            return
        if os.name == "nt":
            import msvcrt

            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


class LiveRun:
    def __init__(self, manager, run_id, config=None, restore=False):
        self.manager, self.id = manager, run_id
        self.root = safe_output_path(manager.root, "live_sessions", run_id)
        self.lock = RLock()
        self.command_lock = Lock()
        self.thread = None
        self.history, self.frames = [], []
        self.control = RunControl(self._acknowledge)
        self.start_clock = self.pause_clock = None
        if restore:
            self.state = json.loads((self.root / "session.json").read_text())
            self.config = validate_live_config(self.state["config"])
            self.history = self._read_lines("history.jsonl")
            self.frames = self._read_lines("frames.jsonl")
            if self.state["status"] not in TERMINAL:
                self.state.update(
                    status="interrupted",
                    termination_reason="server_interrupted",
                    ended_at=utc_now(),
                    wall_elapsed_s=self.history[-1]["wall_elapsed_s"] if self.history else 0.0,
                )
                self._persist()
            elif self.state["status"] == "completed":
                try:
                    self._check_manifest()
                except (ValueError, OSError) as exc:
                    self.state.update(
                        status="failed",
                        termination_reason="recording_integrity_error",
                        error=str(exc),
                    )
                    self._persist()
            self._export_history()
        else:
            self.config = config
            self.root.mkdir(parents=True, exist_ok=False)
            self.state = {
                "schema_version": 1,
                "id": run_id,
                "status": "queued",
                "config": asdict(config),
                "created_at": utc_now(),
                "started_at": None,
                "ended_at": None,
                "termination_reason": None,
                "error": None,
                "provenance": runtime_provenance(),
                "model": "direct_wire_2d",
                "spatial_unit": "lattice_cell",
                "time_unit": "model_step",
                "experimental_validation": "not_established",
                "render_depth": "one illustrative display cell; not a physical thickness",
                "frame_stride": max(
                    1, math.ceil((len(dendrite_time_grid(config)) - 1) / (MAX_FRAMES - 1))
                ),
                "output_path": f"dendrites/live/{run_id}",
                "wall_elapsed_s": 0.0,
                "paused_wall_s": 0.0,
            }
            self._persist()

    def _read_lines(self, name):
        path = self.root / name
        if not path.exists():
            return []
        rows = []
        lines = path.read_bytes().splitlines(keepends=True)
        for n, line in enumerate(lines):
            if not line.endswith(b"\n") and n == len(lines) - 1:
                self.state["recovery_notice"] = f"Ignored an incomplete trailing record in {name}"
                break
            rows.append(json.loads(line))
        return rows

    def _persist(self):
        save_json(self.state, self.root / "session.json")

    def _append(self, name, record):
        with (self.root / name).open("ab") as handle:
            handle.write(encode_json(record) + b"\n")
            handle.flush()

    def _export_history(self):
        if self.history:
            with (self.root / "history.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.history[0]))
                writer.writeheader()
                writer.writerows(self.history)

    def _record_manifest(self):
        paths = [self.root / name for name in ("history.jsonl", "frames.jsonl", "history.csv")]
        output = safe_output_path(self.manager.root, "dendrites", "live", self.id)
        paths.extend(
            output / name
            for name in (
                "metadata.json",
                "params.json",
                "metrics.json",
                "timeseries.csv",
                "morphology.npz",
            )
        )
        self.state["integrity_manifest"] = {
            str(path.relative_to(self.manager.root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }

    def _check_manifest(self):
        manifest = self.state.get("integrity_manifest")
        if not manifest:
            raise ValueError("Completed recording has no final integrity manifest")
        for name, expected in manifest.items():
            path = (self.manager.root / name).resolve()
            if not path.is_relative_to(self.manager.root):
                raise ValueError("Recording manifest escapes its workspace")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Recorded output failed its integrity check: " + name)

    def _acknowledge(self, status):
        with self.lock:
            now = time.monotonic()
            if status == "paused" and self.pause_clock is None:
                self.pause_clock = now
            if status == "running" and self.pause_clock is not None:
                self.state["paused_wall_s"] += now - self.pause_clock
                self.pause_clock = None
            if self.state["status"] not in TERMINAL and self.state["status"] != "cancelling":
                self.state["status"] = status
                self._persist()

    def observe(self, snapshot):
        with self.lock:
            if snapshot["kind"] == "finalizing":
                self.state["status"] = "finalizing"
                self._persist()
                return
            row = {
                "record_index": len(self.history),
                "time": snapshot["time"],
                "wall_elapsed_s": time.monotonic() - self.start_clock,
                "observed_at": utc_now(),
                "interval_index": snapshot["interval_index"],
                "total_intervals": snapshot["total_intervals"],
                "applied_voltage_V": snapshot["applied_voltage_V"],
                "potential_time": snapshot["potential_time"],
                "max_laplace_residual": snapshot["max_laplace_residual"],
                **snapshot["metrics"],
            }
            self._append("history.jsonl", row)
            self.history.append(row)
            index = snapshot["interval_index"]
            if snapshot["kind"] in ("initial", "final") or index % self.state["frame_stride"] == 0:
                frame_index = len(self.frames)
                compressed = gzip.compress(
                    encode_json({**snapshot, "frame_index": frame_index}), mtime=0
                )
                path = self.root / f"frame_{frame_index:06d}.json.gz"
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as handle:
                    handle.write(compressed)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
                frame = {
                    "frame_index": frame_index,
                    "time": snapshot["time"],
                    "interval_index": index,
                    "sha256": hashlib.sha256(compressed).hexdigest(),
                    "bytes": len(compressed),
                }
                self._append("frames.jsonl", frame)
                self.frames.append(frame)
            self.state["wall_elapsed_s"] = time.monotonic() - self.start_clock

    def start(self):
        self.thread = Thread(target=self._work, name="pedot-live-" + self.id, daemon=True)
        self.thread.start()

    def _work(self):
        self.start_clock = time.monotonic()
        try:
            with self.lock:
                self.state.update(started_at=utc_now())
                if self.state["status"] == "queued":
                    self.state["status"] = "running"
                self._persist()
            result = run_dendrite(
                self.config,
                self.id,
                self.manager.root,
                "live",
                observer=self.observe,
                control=self.control,
            )
            with self.lock:
                self.state.update(
                    status="completed",
                    termination_reason="bridged" if result["bridged"] else "horizon_reached",
                    final_metrics={k: v for k, v in result.items() if k != "run_dir"},
                )
        except SimulationCancelled:
            with self.lock:
                self.state.update(status="cancelled", termination_reason="user_cancelled")
        except Exception as exc:
            with self.lock:
                self.state.update(
                    status="failed",
                    termination_reason="error",
                    error=f"{type(exc).__name__}: {exc}",
                )
        finally:
            with self.lock:
                now = time.monotonic()
                if self.pause_clock is not None:
                    self.state["paused_wall_s"] += now - self.pause_clock
                    self.pause_clock = None
                self.state.update(ended_at=utc_now(), wall_elapsed_s=now - self.start_clock)
                try:
                    self._export_history()
                    if self.state["status"] == "completed":
                        if runtime_provenance() != self.state["provenance"]:
                            raise ValueError(
                                "Source or display files changed during this run; repeat after restarting"
                            )
                        self._record_manifest()
                except Exception as exc:
                    self.state.update(
                        status="failed",
                        termination_reason="output_error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                self._persist()

    def command(self, command):
        with self.command_lock:
            self._command(command)

    def _command(self, command):
        # Release the state lock before acquiring the checkpoint condition.
        # Checkpoint acknowledgement takes these locks in the opposite order.
        with self.lock:
            status = self.state["status"]
            allowed = {
                "pause": {"running"},
                "resume": {"paused", "pausing"},
                "cancel": {"queued", "running", "pausing", "paused"},
            }
            if command not in allowed or status not in allowed[command]:
                raise ValueError(f"Cannot {command} a run in state {status}")
            self.state["status"] = {
                "pause": "pausing",
                "resume": "running",
                "cancel": "cancelling",
            }[command]
            self._persist()
        getattr(self.control, command)()

    def read_frame(self, index):
        with self.lock:
            if index < 0 or index >= len(self.frames):
                raise ValueError("Frame index is outside the recorded history")
            record = dict(self.frames[index])
        payload = (self.root / f"frame_{index:06d}.json.gz").read_bytes()
        if hashlib.sha256(payload).hexdigest() != record["sha256"]:
            raise ValueError("Recorded frame failed its integrity check")
        return json.loads(gzip.decompress(payload))

    def summary(self):
        with self.lock:
            timing = {}
            if self.start_clock is not None and self.state["status"] not in TERMINAL:
                now = time.monotonic()
                timing = {
                    "wall_elapsed_s": now - self.start_clock,
                    "paused_wall_s": self.state["paused_wall_s"]
                    + (now - self.pause_clock if self.pause_clock is not None else 0.0),
                }
            return {
                **self.state,
                **timing,
                "record_count": len(self.history),
                "frame_count": len(self.frames),
                "latest": dict(self.history[-1]) if self.history else None,
            }

    def update(self, after_record=-1, frame_index=None):
        with self.lock:
            if after_record < -1 or after_record >= max(1, len(self.history)):
                raise ValueError("Invalid history cursor")
            records = self.history[after_record + 1 : after_record + 1001]
            index = len(self.frames) - 1 if frame_index is None else frame_index
            result = {
                **self.summary(),
                "history": records,
                "frames": list(self.frames),
                "next_record": records[-1]["record_index"] if records else after_record,
            }
        result["frame"] = self.read_frame(index) if index >= 0 else None
        return result


class LiveManager:
    """One active solver per workspace; completed sessions remain inspectable."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.workspace_lock = WorkspaceLock(self.root)
        self.lock = RLock()
        self.runs = {}
        self.token = secrets.token_urlsafe(32)
        self.provenance = runtime_provenance()
        try:
            sessions = self.root / "live_sessions"
            if sessions.exists():
                for path in sorted(sessions.glob("*/session.json")):
                    validate_id(path.parent.name)
                    if path.parent.resolve().parent != sessions.resolve():
                        raise ValueError("Session directory escapes the selected workspace")
                    run = LiveRun(self, path.parent.name, restore=True)
                    self.runs[run.id] = run
        except Exception:
            self.workspace_lock.close()
            raise

    def start(self, values):
        config = validate_live_config(values)
        with self.lock:
            if runtime_provenance() != self.provenance:
                raise RuntimeError(
                    "Source or display files changed; restart the live server before a new run"
                )
            if any(
                r.summary()["status"] not in TERMINAL or (r.thread and r.thread.is_alive())
                for r in self.runs.values()
            ):
                raise RuntimeError(
                    "A simulation is already active; finish or cancel it before starting another"
                )
            if len(self.runs) >= MAX_SESSIONS:
                raise ValueError(
                    "This workspace contains 100 sessions; choose a new output directory"
                )
            run_id = (
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(4)
            )
            run = LiveRun(self, run_id, config)
            self.runs[run_id] = run
            run.start()
            return run

    def get(self, run_id):
        validate_id(run_id)
        with self.lock:
            if run_id not in self.runs:
                raise KeyError("Unknown session")
            return self.runs[run_id]

    def summaries(self):
        with self.lock:
            return [run.summary() for run in reversed(list(self.runs.values()))]

    def close(self):
        with self.lock:
            runs = list(self.runs.values())
        for run in runs:
            if run.thread and run.thread.is_alive():
                run.control.cancel()
                run.thread.join(timeout=30)
                if run.thread.is_alive():
                    raise RuntimeError("A solver is still finalizing; workspace lock retained")
        self.workspace_lock.close()
