"""Actual solver/observer parity, control lifecycle, recording and local API safety."""

import gzip
import http.client
import json
from dataclasses import asdict, replace
from threading import Event, Thread
import time

import numpy as np
import pytest

from pedot_sim.dendrites import (
    DendriteConfig,
    simulate_dendrites,
    run_dendrite,
    morphology_metrics,
    initial_electrodes,
)
from pedot_sim.live import LiveManager, LiveRun, validate_live_config, encode_json, TERMINAL
from pedot_sim.live_server import LiveHTTPServer
from pedot_sim.progress import RunControl, SimulationCancelled


def tiny(**changes):
    return replace(
        DendriteConfig(nx=19, ny=13, wire_length=4, n_particles=50, steps=8, snapshot_stride=2),
        **changes,
    )


def until(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Expected state did not arrive before timeout")


@pytest.mark.parametrize("transport_scheme", ["exponential", "upwind"])
@pytest.mark.parametrize("seed", [1, 17, 432])
def test_observation_cannot_change_the_seeded_calculation(seed, transport_scheme):
    config = tiny(seed=seed, transport_scheme=transport_scheme)
    baseline = simulate_dendrites(config)
    seen = []

    def observe(snapshot):
        seen.append((snapshot["kind"], snapshot["time"], dict(snapshot["metrics"])))
        # Even a faulty observer cannot mutate the solver's arrays or metrics.
        for key in ("owner", "initial_owner", "potential_V", "potential_owner", "mobile_positions"):
            snapshot[key][...] = 0
        snapshot["metrics"]["deposited_cells"] = -100

    observed = simulate_dendrites(config, observer=observe, control=RunControl())
    for key in (
        "owner",
        "initial_owner",
        "mobile_positions",
        "potential_V",
        "potential_owner",
        "snapshots",
        "snapshot_times",
    ):
        np.testing.assert_array_equal(baseline[key], observed[key])
    assert baseline["records"] == observed["records"]
    assert seen[0][0] == "initial" and seen[0][1] == 0
    assert seen[-1][0] == "final" and seen[-1][1] == config.steps
    assert all(a[1] < b[1] for a, b in zip(seen, seen[1:]))
    assert len(seen) == len(baseline["records"]) + 1


@pytest.mark.parametrize("transport_scheme", ["exponential", "upwind"])
def test_pause_resume_keeps_model_time_and_rng_identical(transport_scheme):
    c = tiny(steps=12, transport_scheme=transport_scheme)
    paused = Event()
    control = RunControl(lambda phase: paused.set() if phase == "paused" else None)
    seen = []
    results = []

    def observer(s):
        seen.append(s["time"])
        if len(seen) == 3:
            control.pause()

    thread = Thread(
        target=lambda: results.append(simulate_dendrites(c, observer=observer, control=control))
    )
    thread.start()
    assert paused.wait(5)
    frozen = list(seen)
    assert thread.is_alive()
    # A pause acknowledgement happens under the control condition before waiting.
    assert seen == frozen
    control.resume()
    thread.join(10)
    assert not thread.is_alive()
    np.testing.assert_array_equal(results[0]["owner"], simulate_dendrites(c)["owner"])
    assert results[0]["records"] == simulate_dendrites(c)["records"]


def test_cancelled_run_is_not_marked_completed(tmp_path):
    control = RunControl()

    def observer(s):
        if s["kind"] == "initial":
            control.cancel()

    with pytest.raises(SimulationCancelled):
        run_dendrite(tiny(), "cancelled", tmp_path, "live", observer=observer, control=control)
    root = tmp_path / "dendrites/live/cancelled"
    assert json.loads((root / "metadata.json").read_text())["status"] == "cancelled"
    assert not (root / "metrics.json").exists()


def test_completion_measures_are_distinct():
    c = tiny()
    owner = initial_electrodes(c)
    initial = owner.copy()
    start = morphology_metrics(owner, initial, c.n_particles, c, 0.0)
    assert start["minimum_gap_cells"] == c.nx - 2 * c.wire_length
    assert (
        start["horizon_fraction"]
        == start["attachment_fraction"]
        == start["gap_closure_fraction"]
        == 0
    )
    final = morphology_metrics(owner, initial, c.n_particles, c, c.steps)
    assert (
        final["horizon_fraction"] == 1
        and not final["bridged"]
        and final["gap_closure_fraction"] == 0
    )
    owner[c.ny // 2, c.wire_length : c.nx - c.wire_length] = 1
    deposited = np.count_nonzero((owner > 0) & (initial == 0))
    bridge = morphology_metrics(owner, initial, c.n_particles - deposited, c, 2.0)
    assert bridge["minimum_gap_cells"] == 0 and bridge["bridged"] and bridge["horizon_fraction"] < 1
    assert bridge["attachment_fraction"] < 1


@pytest.mark.parametrize(
    "bad",
    [
        {"nx": 101, "ny": 101},
        {"n_particles": 5001, "nx": 101, "ny": 99},
        {"period_steps": 0.0001},
        {"steps": 20001, "integration_dt": 1, "period_steps": 100},
        {"amplitude_V": float("inf")},
        {"steps": True},
        {"transport_scheme": "unknown"},
        {"transport_scheme": False},
        {"transport_scheme": []},
        {"unknown": 1},
    ],
)
def test_live_resource_and_parameter_limits(bad):
    values = asdict(tiny())
    values.update(bad)
    with pytest.raises((ValueError, TypeError)):
        validate_live_config(values)


def test_json_never_exports_nonfinite_values():
    with pytest.raises(ValueError):
        encode_json({"value": float("nan")})
    assert json.loads(encode_json({"x": np.array([1.0, 2.0]), "n": np.int64(3)})) == {
        "x": [1.0, 2.0],
        "n": 3,
    }


def test_workspace_lock_and_crash_recovery(tmp_path):
    manager = LiveManager(tmp_path)
    with pytest.raises(RuntimeError, match="owns"):
        LiveManager(tmp_path)
    run = LiveRun(manager, "abandoned", tiny())
    run.state["status"] = "running"
    run._persist()
    manager.close()
    restored = LiveManager(tmp_path)
    assert restored.get("abandoned").summary()["status"] == "interrupted"
    assert restored.get("abandoned").summary()["termination_reason"] == "server_interrupted"
    restored.close()


def test_real_manager_run_recording_replay_and_frame_integrity(tmp_path):
    manager = LiveManager(tmp_path)
    try:
        run = manager.start(asdict(tiny()))
        with pytest.raises(RuntimeError, match="active"):
            manager.start(asdict(tiny()))
        run.thread.join(20)
        assert not run.thread.is_alive()
        summary = run.summary()
        assert summary["status"] == "completed", summary
        assert summary["termination_reason"] == "horizon_reached"
        assert len(run.history) == summary["latest"]["total_intervals"] + 1
        first, last = run.read_frame(0), run.read_frame(len(run.frames) - 1)
        assert first["time"] == 0 and last["time"] == tiny().steps
        with np.load(tmp_path / summary["output_path"] / "morphology.npz") as archive:
            np.testing.assert_array_equal(last["owner"], archive["owner"])
            np.testing.assert_array_equal(last["potential_V"], archive["potential_V"])
        assert (run.root / "history.csv").is_file()
        assert len(run.frames) <= 301
        with pytest.raises(ValueError):
            run.command("pause")
        page = run.update(-1, 0)
        assert page["frame"]["time"] == 0
        assert page["history"][-1]["time"] == tiny().steps
        data = run.root / "frame_000000.json.gz"
        original = data.read_bytes()
        data.write_bytes(gzip.compress(b"{}"))
        with pytest.raises(ValueError, match="integrity"):
            run.read_frame(0)
        data.write_bytes(original)
    finally:
        manager.close()
    restored = LiveManager(tmp_path)
    assert restored.get(run.id).read_frame(0) == first
    restored.close()


def test_manager_cancellation_retains_observed_history(tmp_path):
    manager = LiveManager(tmp_path)
    try:
        run = manager.start(asdict(tiny(steps=10000)))
        until(lambda: len(run.history) >= 3)
        run.command("pause")
        until(lambda: run.summary()["status"] == "paused")
        before = len(run.history)
        assert run.thread.is_alive() and run.summary()["status"] == "paused"
        run.command("cancel")
        run.thread.join(10)
        assert run.summary()["status"] == "cancelled"
        assert len(run.history) == before
        assert run.summary()["latest"]["horizon_fraction"] < 1
        assert (run.root / "history.csv").exists()
    finally:
        manager.close()


@pytest.fixture
def http_server(tmp_path):
    manager = LiveManager(tmp_path)
    server = LiveHTTPServer(manager, 0)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(5)
    manager.close()


def request(server, path, body=None, headers=None):
    port = server.server_port
    all_headers = {"Host": f"127.0.0.1:{port}"}
    if body is not None:
        all_headers.update(
            {
                "Origin": f"http://127.0.0.1:{port}",
                "X-Pedot-Token": server.manager.token,
                "Content-Type": "application/json",
            }
        )
    all_headers.update(headers or {})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request("POST" if body is not None else "GET", path, body=body, headers=all_headers)
    response = connection.getresponse()
    payload = response.read()
    status = response.status
    response_headers = dict(response.getheaders())
    connection.close()
    return status, payload, response_headers


def test_real_http_bootstrap_assets_and_reference(http_server):
    code, body, headers = request(http_server, "/api/bootstrap")
    data = json.loads(body)
    assert code == 200 and data["token"] == http_server.manager.token
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors" in headers["Content-Security-Policy"]
    for path in ["/", "/app.js", "/app.css", "/plotly.min.js"]:
        code, body, _ = request(http_server, path)
        assert code == 200 and len(body) > 100
    code, body, _ = request(http_server, "/api/example")
    assert code == 200 and len(json.loads(body)["samples"]) == 11
    assert not http_server.manager.runs  # Read-only example never creates a session.
    code, body, _ = request(http_server, "/api/reference")
    data = json.loads(body)
    assert code == 200 and len(data["tables"]["frequency_morphology"]) == 12
    assert data["metadata"]["dataset_doi"] == "10.6084/m9.figshare.16814710.v1"


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "attacker.example"},
        {"Origin": "https://attacker.example"},
        {"X-Pedot-Token": "wrong"},
        {"Origin": "null"},
    ],
)
def test_cross_origin_mutation_is_rejected(http_server, headers):
    code, _, _ = request(http_server, "/api/runs", json.dumps({"config": asdict(tiny())}), headers)
    assert code == 403
    assert not http_server.manager.runs


@pytest.mark.parametrize(
    "body", ["{}", "[]", '{"config":{"amplitude_V":NaN}}', '{"config":{"unexpected":"<script>"}}']
)
def test_malformed_or_unsafe_configuration_rejected(http_server, body):
    code, _, _ = request(http_server, "/api/runs", body)
    assert code == 400 and not http_server.manager.runs


def test_api_start_stop_and_output_boundaries(http_server):
    code, body, _ = request(
        http_server, "/api/runs", json.dumps({"config": asdict(tiny(steps=10000))})
    )
    assert code == 201
    run_id = json.loads(body)["id"]
    run = http_server.manager.get(run_id)
    until(lambda: len(run.history) > 0)
    code, body, _ = request(http_server, f"/api/runs/{run_id}?after=-1")
    assert code == 200 and json.loads(body)["frame"]["time"] >= 0
    for tail in [
        "recording/../../.live.lock",
        "recording/%2e%2e/session.json",
        "recording/.live.lock",
        "results/../../../../etc/passwd",
    ]:
        assert request(http_server, f"/api/artifacts/{run_id}/" + tail)[0] == 400
    code, _, _ = request(http_server, f"/api/runs/{run_id}/cancel", "{}")
    assert code == 200
    run.thread.join(10)
    assert run.summary()["status"] == "cancelled"
    code, body, _ = request(http_server, f"/api/artifacts/{run_id}/recording/history.csv")
    assert code == 200 and b"time" in body
    assert request(http_server, f"/api/runs/{run_id}?frame=-1")[0] == 400
    assert request(http_server, f"/api/runs/{run_id}?after=10000000")[0] == 400
    assert run.summary()["status"] in TERMINAL


@pytest.mark.parametrize(
    "changes",
    [
        {"amplitude_V": True},
        {"species_charge_sign": False},
        {"diffusion_cells2_per_step": 1e300},
        {"mobility_cells2_per_V_step": 1e300},
    ],
)
def test_live_rejects_boolean_and_excessive_transport_work(changes):
    with pytest.raises(ValueError):
        validate_live_config({**asdict(tiny()), **changes})


def test_zero_drive_has_zero_dimensioned_field_residual():
    seen = []
    result = simulate_dendrites(tiny(amplitude_V=0, offset_V=0), observer=seen.append)
    assert result["max_laplace_residual"] == 0
    assert all(frame["max_laplace_residual"] == 0 for frame in seen)
    assert all(np.count_nonzero(frame["potential_V"]) == 0 for frame in seen)


def test_recording_detects_modified_history_after_restart(tmp_path):
    manager = LiveManager(tmp_path)
    run = manager.start(asdict(tiny()))
    run.thread.join(20)
    assert run.summary()["status"] == "completed"
    manager.close()
    history = run.root / "history.jsonl"
    rows = history.read_text().splitlines()
    row = json.loads(rows[0])
    row["deposited_cells"] = 999
    rows[0] = json.dumps(row)
    history.write_text("\n".join(rows) + "\n")
    restored = LiveManager(tmp_path)
    try:
        state = restored.get(run.id).summary()
        assert state["status"] == "failed"
        assert state["termination_reason"] == "recording_integrity_error"
    finally:
        restored.close()


def test_partial_last_record_is_explicitly_reported_on_recovery(tmp_path):
    manager = LiveManager(tmp_path)
    run = LiveRun(manager, "torn", tiny())
    run.state["status"] = "running"
    run._persist()
    (run.root / "history.jsonl").write_text('{"wall_elapsed_s":2,"time":1}\n{"time":')
    manager.close()
    restored = LiveManager(tmp_path)
    try:
        state = restored.get("torn").summary()
        assert state["status"] == "interrupted" and state["record_count"] == 1
        assert "incomplete trailing record" in state["recovery_notice"]
    finally:
        restored.close()


def test_changed_source_requires_restart(tmp_path, monkeypatch):
    import pedot_sim.live as live

    manager = LiveManager(tmp_path)
    try:
        monkeypatch.setattr(live, "runtime_provenance", lambda: {"source_sha256": "changed"})
        with pytest.raises(RuntimeError, match="restart"):
            manager.start(asdict(tiny()))
        assert not manager.runs
    finally:
        manager.close()


def test_resume_then_pause_before_worker_wakes_is_acknowledged(tmp_path):
    manager = LiveManager(tmp_path)
    try:
        run = manager.start(asdict(tiny(steps=10000)))
        until(lambda: len(run.history) >= 2)
        run.command("pause")
        until(lambda: run.summary()["status"] == "paused")
        frozen = len(run.history)
        # Force the valid scheduling case where both commands precede the wakeup.
        with run.control._condition:
            run.command("resume")
            run.command("pause")
        until(lambda: run.summary()["status"] == "paused")
        assert len(run.history) == frozen
        run.command("cancel")
        run.thread.join(10)
        assert run.summary()["status"] == "cancelled"
    finally:
        manager.close()


def test_paged_history_contains_every_record_once(tmp_path):
    manager = LiveManager(tmp_path)
    try:
        run = manager.start(
            asdict(
                tiny(
                    steps=1020,
                    n_particles=1,
                    diffusion_cells2_per_step=0,
                    mobility_cells2_per_V_step=0,
                    attachment_probability=0,
                )
            )
        )
        run.thread.join(20)
        assert run.summary()["status"] == "completed"
        first = run.update(-1)
        second = run.update(first["next_record"])
        all_rows = first["history"] + second["history"]
        assert len(first["history"]) == 1000
        assert [r["record_index"] for r in all_rows] == list(range(1021))
        assert all_rows[-1]["time"] == 1020 and len(run.frames) <= 301
    finally:
        manager.close()


def test_browser_cannot_read_token_from_a_foreign_origin(http_server):
    for headers in ({"Origin": "https://example.com"}, {"Host": "example.com"}):
        assert request(http_server, "/api/bootstrap", headers=headers)[0] == 403


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": ""},
        {"X-Pedot-Token": ""},
        {"Content-Type": "text/plain"},
        {"Transfer-Encoding": "chunked"},
        {"Content-Length": "65537"},
    ],
)
def test_control_request_headers_fail_closed(http_server, headers):
    code, _, _ = request(http_server, "/api/runs", "{}", headers)
    assert code in (400, 403)
    assert not http_server.manager.runs


def test_exported_charts_have_isolated_script_permissions(http_server, tmp_path):
    run = LiveRun(http_server.manager, "exports", tiny())
    http_server.manager.runs[run.id] = run
    (run.root / "chart.html").write_text("<script>document.title='chart';</script>")
    code, _, headers = request(http_server, "/api/artifacts/exports/recording/chart.html")
    assert code == 200
    csp = headers["Content-Security-Policy"]
    assert "sandbox allow-scripts allow-downloads;" in csp
    assert "allow-same-origin" not in csp and "connect-src 'none'" in csp
    outside = tmp_path / "private.json"
    outside.write_text('{"private":true}')
    (run.root / "escape.json").symlink_to(outside)
    assert request(http_server, "/api/artifacts/exports/recording/escape.json")[0] == 400
