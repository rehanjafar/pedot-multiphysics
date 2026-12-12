# Direct-wire transport verification

This change improves the numerical behavior of the charged-aggregate **model**. It is not a fit to measured PEDOT dendrites, and it does not make the result a quantitative fabrication prediction.

## What changed

For a unit lattice edge from cell `i` to cell `j`, set `b = -z μ (Vj - Vi)`, where `z` is the configured effective charge sign, `μ` the model mobility, and `V` the Laplace solution. Let `D` be the model diffusion coefficient and `p = b/D` the signed, dimensionless edge Péclet number. With no drift, both hop rates are `D`.

The original upwind rule assigns `q(i,j) = D + max(b, 0)`. It preserves the sign of drift but not the drift–diffusion equilibrium over a finite edge. For example, at `p = 4`, it gives a forward/reverse rate ratio of 5; the steady drift–diffusion ratio is `exp(4) ≈ 54.60`.

The new exponentially fitted edge uses the [Scharfetter–Gummel discretization](https://doi.org/10.1109/T-ED.1969.16566), originally developed for semiconductor carrier transport. It solves the local steady, constant-coefficient flux equation `J = b c − D dc/dx`. This gives:

```text
q(i,j) =  b / (1 − exp(−p))
q(j,i) = −b / (1 − exp( p))
J      = q(i,j) c(i) − q(j,i) c(j)
```

The implementation uses `expm1`, a small-bias expansion, and the directed limit `max(b, 0)` when `D = 0`. The ratio is `exp(p)` for `D > 0`, so a fixed-field no-flux exponential density balances both directions at every interior edge. The exterior remains reflecting. This does not imply that a driven, depositing system should reach equilibrium.

## What is verified

- A manufactured nonzero steady flux is recovered across a unit edge for both drift directions and six drift strengths.
- On a nonuniform two-dimensional manufactured voltage map, the **same rate construction used by simulation** balances every interior edge at the exponential equilibrium and has zero exterior hop rate.
- At zero drift, near zero bias, and in the drift-only limit, the rates stay nonnegative and approach the expected values, including finite extremes.
- The direct-wire integration tests still check aggregate inventory, occupancy, conductive connectivity, polarity transitions, seed repeatability, and first electrical contact. Campaign analysis keeps schemes separate, even when the same seed appears under both schemes.
- The fixed-strip solver is unchanged; its separate verification results are in [Verification results](VERIFICATION_RESULTS.md).

Run the direct-wire verification tests from the repository root:

```sh
python -m pytest tests/test_dendrite_transport.py tests/test_dendrites.py tests/test_dendrite_ensembles.py
```

## Representative replay and runtime

For the supplied 61 × 41 example (500 aggregates, 400 model steps), replayed seeds 42–44 with each scheme. These were solver-only runs; no plot or file-export time is included.

| Solver | Deposited cells (seeds 42 / 43 / 44) | Median elapsed |
| --- | --- | ---: |
| Prior revision, upwind | 229 / 190 / 206 | 4.67 s |
| Current revision, explicit upwind | 229 / 190 / 206 | 3.94 s |
| Current revision, exponential | 188 / 199 / 207 | 3.73 s |

All three explicit-upwind replays agreed with the prior revision in final lattice SHA-256 and stored metrics under the same Python and dependency environment. These are specific replay checks, not a cross-platform reproducibility promise. The exponential runs conserved all 500 aggregates and the maximum Laplace residual was below 2.1 × 10⁻¹⁴. No run bridged by the planned horizon; three runs per scheme do not establish a change in bridging probability. The timings are illustrative single-host measurements with three samples and no claim about other hardware or workloads.

## Reproducing legacy campaigns

- `DendriteConfig()` in Python defaults to `transport_scheme="exponential"`. The maintained `configs/example_dendrites.json` explicitly selects it.
- For a pre-existing input JSON or archived `params.json` without this key, the CLI interprets it as `"upwind"`. To compare both schemes, start from the same parameters, put each scheme explicitly in its respective JSON, keep the same seeds, and use different run or campaign identifiers. A campaign distinguishes schemes as separate model conditions.
- Source fingerprints are still checked before resuming a campaign. An old campaign should not be resumed under a new revision, even when the same scheme is selected. Keep the original revision and environment for strict historical reproducibility.

## What remains unvalidated

The new rate fixes the discrete transport law, not the material model. It does not calibrate lattice spacing, elapsed model steps, effective charge sign, diffusion, mobility, voltage threshold, or attachment kinetics against an experiment. The solver still uses ideal equipotential conducting networks, lacks an explicit counter-reaction or interfacial impedance, and deposits an aggregate over a phenomenological attachment rule. Field/attachment coupling still advances in finite intervals; comparing different integration intervals and lattice resolutions remains necessary before making claims about predicted morphology. Agreement with one numerical scheme or a visually plausible image is not evidence of experimental validity.

A defensible calibration would require physical dimensions and voltage/current traces, time-stamped morphology with a spatial scale, bath/composition conditions, and repeated growth or bridge outcomes. Fit against a subset and test predictions against independent outcomes with reported uncertainty. Do not convert counts to deposited mass or model steps to seconds without a justified mapping.

For independent face-flux balances, manufactured-field convergence and the time-grid limits, see the [wire field audit](WIRE_FIELD_AUDIT.md).
