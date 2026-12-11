# Live research workflow — 0.5

The observatory connects the directly driven wire solver to a local browser.
Its frames are numerical observations produced during integration. A rotating
camera or replay is a presentation operation; it does not advance the simulation.

## Start and inspect

Install the package as described in the README, then run:

```sh
pedot-sim serve-live --output-base data/live_workspace --open-browser
```

Use `--port 8766` if the default port is occupied. Port `0` selects an available
port and prints its address. The service always binds to `127.0.0.1`; there is no
remote-binding option. Keep the terminal running while using the viewer.

1. Set the wire geometry, electrical waveform, aggregate dynamics and random seed. Under **Aggregate dynamics**, choose exponential transport (the default for new runs) or legacy upwind for comparison. The chosen scheme is recorded in the run configuration. Older observatory recordings without this setting used upwind.
2. Start the simulation. A unique session preserves the requested configuration.
3. Inspect the network, potential or field views and the completion measures.
4. Pause waits for a numerical checkpoint. Resume continues the same random state.
   Stop cancels at a checkpoint and retains observations already written.
5. After integration, the status becomes `finalizing` while scientific exports are
   written. `completed` requires the final exports and integrity manifest.
6. Use the frame slider or Play recording to inspect saved frames. Follow live
   returns to the newest recorded frame. The graph cursor marks the viewed frame;
   summary cards always report the latest solver state, even during replay.

Stop the service with Ctrl+C. Restart with the same directory to inspect recordings.
Interrupted and cancelled calculations are not resumed from disk; start a new
session to repeat the same seed/configuration. In-memory pause/resume preserves the
calculation exactly. A second server cannot claim an active workspace. Editing
source/display files requires a server restart before another run; a detected
change during a run prevents a successful final status.

## What completion means

| Display | Definition | Interpretation |
|---|---|---|
| Horizon elapsed | `elapsed_model_steps / requested_steps` | Fraction of the planned numerical horizon; can reach 100% without a bridge |
| Aggregate attachment | Deposited cells / initial mobile aggregates | Conserved lattice inventory; not polymer mass or chemical conversion |
| Remaining gap | Minimum taxicab distance between the two conductor networks, minus one | Number of intervening fluid cells using four-neighbor contact |
| Gap closure | `1 - remaining_gap / initial_gap` | Geometric approach in the lattice; not a calibrated completion probability |
| Conducting bridge | Orthogonally adjacent opposite conductor labels | Stops the ideal-conductor model at first contact |
| Inventory residual | Deposited + mobile − initial aggregate count | Numerical conservation, not electrochemical charge balance |
| Electrical residual | Largest recorded discrete Laplace residual in V/cell² | Solver consistency; not validation of interface physics |

The gap is a lattice-distance diagnostic, not a resolved path of fluid transport.
It does not account for curvature, finite conductivity or the physical impedance
of a dendritic junction. A planned horizon and a successful bridge are separate
outcomes. A failed, cancelled or interrupted session remains incomplete.

## Spatial and temporal interpretation

The numerical geometry is **two-dimensional**. Each conducting cell in the network
view is extruded by one illustrative display cell. The gold wire, driven deposit
and grounded deposit have distinct labels. This view does not measure thickness,
volume, roughness, porosity or a three-dimensional transport field.

The potential surface height is volts. Its color range is fixed to
`±(abs(offset_V) + amplitude_V)`. The field surface height is V/cell, using centered
differences inside the grid and one-sided differences at boundaries; conductor
cells are omitted. A fixed logarithmic color scale spans six decades below the
conservative bound `sqrt(2) * (abs(offset_V) + amplitude_V)`. Values below its
display floor share a color, including zero. The height and hover value retain
the linear numerical value. Surface z-axis ranges may adapt to the displayed frame.

Field snapshots explicitly retain their **pre-attachment geometry** and midpoint
time, which differ from the post-attachment network at an interval's end. A final
shorted geometry is never solved under unequal ideal conductor potentials. No
intermediate geometry is inferred between recorded frames. Graphs retain every
integration record; they are not calculated from the sampled spatial frames.

Model steps are not seconds, drive period is not laboratory frequency, and one
aggregate is not one monomer or a known polymer mass. The scientific-evidence tab
keeps published Hz/seconds/mm² observations separate from these lattice results.

The confirmed experiment drives one Au wire and grounds the other. The primary
study also describes interfacial charge-transfer and capacitive processes and
growth after electrical contact; the present ideal-conductor lattice model does
not resolve those processes. See [Janzakova et al.](https://doi.org/10.1038/s41467-021-27274-9),
[the model motivation](https://doi.org/10.1038/s41598-022-10082-6) and the repository's
[scientific basis](SCIENTIFIC_BASIS.md). Numerical agreement and polished figures
alone cannot establish empirical predictive accuracy.

## Recorded data

Under the chosen workspace:

```text
live_sessions/<session>/
  session.json                 configuration, status, timing, provenance, hashes
  history.jsonl                initial state plus every completed integration interval
  history.csv                  readable export after completion/cancellation/recovery
  frames.jsonl                 sampled frame times, sizes and SHA-256 digests
  frame_000000.json.gz          full-precision arrays and metrics for one state
dendrites/live/<session>/
  params.json, metadata.json, metrics.json
  timeseries.csv, morphology.npz
  views/                       PNG/SVG/interactive HTML/OBJ scientific gallery
```

Each history row contains a sequential index, model time, wall-clock elapsed time,
UTC observation timestamp, interval number, waveform value, solved-field time,
residual and morphological metrics. The initial row is time zero, not a completed
interval. Wall time includes pauses; paused wall time is reported separately.
Spatial frames include owner labels, initial wire labels, mobile positions,
potential values and the geometry used to solve that potential.

The frame stride is `ceil(integration_intervals / 300)`, with a minimum of one.
Initial and final states are always captured for successfully integrated runs.
Cancellation can leave the most recent spatial frame earlier than the final scalar
record; both timestamps remain visible. At most 301 spatial frames are retained.
The scalar stream is served in pages of 1,000 rows; the interface labels a history
that is still loading. Changing sessions clears the previous session's plots.

Compressed frames are atomically replaced and hash-checked when read. The final
manifest covers history, frame index and core numerical exports; reopening a
completed session checks these hashes. Each frame has its own separate digest.
Hash checks detect accidental modification; they are not digital signatures.
An incomplete trailing log record after a crash is ignored with an explicit
recovery notice. A nonterminal session found after acquiring the workspace lock
becomes `interrupted`, never completed. Files are not automatically deleted.

Source and dependency fingerprints identify the recording environment; a separate
presentation fingerprint covers the web assets. Diagnostics also show the current
viewer environment, so replaying old data with a newer viewer is distinguishable.

## Local service boundaries

One solver runs per workspace. Live requests are capped at 10,000 lattice cells,
5,000 aggregates, 20,000 integration intervals and 100 sessions per directory.
A conservative transport-work bound also rejects excessive rates or duration.
Larger research campaigns use the batch interface. Limits are operational bounds,
not claims that all accepted runs are fast or scientifically resolved.

Mutation requires a matching local Host/Origin and a session token. The service
rejects oversized/nonfinite/non-numeric configuration, arbitrary paths, escaping
symlinks and unknown controls. It does not accept code or remote file paths.
Exported HTML charts run under an isolated browser origin and cannot read live
control tokens. Plotly assets are local; no CDN or telemetry is used by this app.
This is a local research service, not a public multi-user deployment. It is not a
security boundary against other software already running as the same OS user.

## Verification evidence

The 0.5 local suite passes **308 Python tests**, including 44 live-workflow checks.
Observer callbacks deliberately mutate their copied arrays in a parity test;
seeded solver outputs still match the unobserved calculation exactly. Separate
tests cover pause/resume, cancellation, corrupt frame/history detection, crash
recovery, paging, conservation/completion definitions, zero-drive residuals,
resource bounds, real HTTP exchanges, cross-origin denial and isolated HTML exports.

Browser inspection on 2026-11-30 observed a 3,000-step run changing live, pausing at
step 2,956, resuming and completing with 3,001 scalar records and 301 frames. It
correctly reported no bridge at the horizon. The final build was also exercised
with a completed 400-step run (401 records, 201 frames) and a stopped 10,000-step
run retained at step 782. Network/potential/field rendering, replay, diagnostics,
published evidence, a compact layout and an exported interactive 3D chart were
inspected without browser console errors. These are execution checks, not
experimental validation of PEDOT manufacture.
