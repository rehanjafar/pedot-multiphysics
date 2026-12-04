# Active goal and evidence requirements

Goal: finish the repository's research workflow, with accurate live 3D depictions,
process monitoring and completion graphs. Requested presentation: detailed and
sophisticated. Updated 2026-11-30. This goal is not yet achieved.

The merged 0.4 release produces static/offline interactive results after a run.
The 0.5 revision adds a verified local live workflow and durable replay.
The directly driven gold-wire model remains an uncalibrated 2D aggregate model;
rendering an extrusion does not make its transport three-dimensional.

## Completion evidence

| Requirement | Authoritative evidence needed | Current state |
|---|---|---|
| Live 3D | Observe changing geometry/fields while the solver is still running; compare plotted values to emitted states | Browser observed changing network/fields; 2D calculation with labeled illustrative depth |
| Processes as they happen | Timestamped numerical states, run/pause/resume/cancel, truthful status and finalization | Implemented and exercised with actual runs; partial recordings retained |
| Completion graphs | Integration progress distinct from bridging, gap closure, deposited inventory and stopping reason | Four separate measures and time histories; completed unbridged outcome verified |
| Accurate computation | Analytic/conservation/convergence tests; unchanged results with live observation enabled | 308 Python tests pass; seeded observer and pause/resume parity verified |
| Predictive scientific accuracy | Explicit physical mapping, identifiable calibration, independent validation and uncertainties | Not established |
| Detailed depictions | Units, consistent scales, camera persistence, inspected layouts, numerical downloads and replay | Live network/potential/field scenes, diagnostics and evidence panels; static atlas retained |
| Reproducibility and robustness | Durable recorded events, source/configuration provenance, interrupted-run recovery, bounded resources, adversarial API tests | 44 live-workflow checks; isolated exports, integrity manifests and restart recovery |
| Delivery | Current-source build, full tests, actual browser run, reviewed scientific scope, published PR/checks | Local suite and browser verified; see current PR for remote checks |

## Implementation direction

Use an observer/control contract that leaves the numerical update and RNG order
unchanged. Capture actual integration states, not interpolated animation frames.
Keep integration history separate from sampled render frames, preserve complete
scalar history, and label every display timestamp and geometry assumption.

The first live interface targets the confirmed direct-wire experiment and keeps
published observations separately accessible. It must distinguish elapsed
horizon, aggregate attachment, minimum four-neighbor gap and actual bridge
formation. No model time is relabeled seconds or Hertz. Pause/cancel act at
numerical checkpoints; cancelled/failed runs must never enter completed ensembles.

A local-only server exposes a bounded API and only approved output artifacts.
Writes require same-origin authorization, unsafe paths and nonfinite/oversized
inputs are rejected, and the browser contains no executable user configuration.
No arbitrary file paths, Python execution or remote-network binding are exposed.

Do not mark the overall goal complete merely because the live interface works.
Scientific mapping, true spatial-dimensional scope and independent validation
must be audited separately against the original goal.

## Remaining scientific requirements

- A physically justified length/time/aggregate mapping and uncertainty model for
  the intended gold-wire geometry and chemistry.
- Identifiable parameters, calibration on designated measurements and assessment
  on independent withheld experiments. Bundled reference observations do not
  alone establish this mapping or independent validation.
- A justified treatment of interfacial charging, counter-reaction and finite
  deposit conductivity if electrical current or post-contact growth is claimed.
- A true 3D calculation with its own verification before interpreting volume,
  thickness, out-of-plane morphology or volumetric transport.
- Measured inputs and separate models for conductivity, adhesion, porosity,
  mechanical reliability, ageing and other manufacturing properties.

These are evidence requirements, not output-format tasks that can be satisfied
by adding more plots. The detailed live implementation is documented in
[Live research workflow](LIVE_RESEARCH.md).
