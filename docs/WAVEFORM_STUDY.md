# Electrical driving, deposition and first contact

**Question.** How does a square-wave drive change the geometry and kinetics of an
irreversible deposit and the chance of first conducting contact? The response
is that of the direct-wire lattice model. A connected lattice is not an
experimental conductance measurement.

## Reproduce the pilots

From the root of a checkout installed with `python -m pip install -e '.[dev]'`:

```sh
python -m pedot_sim.waveform_study --stage screen --replicates 1 --campaign pilot01 --plan-only
python -m pedot_sim.waveform_study --stage screen --replicates 1 --campaign pilot01
python -m pedot_sim.waveform_study --stage short-gap --replicates 1 --campaign gap01
python experiments/analyze_waveforms.py data/dendrites/pilot01
python experiments/analyze_waveforms.py data/dendrites/gap01
python experiments/contact_controls.py --campaign proximity01 --plan-only
python experiments/contact_controls.py --campaign proximity01
python experiments/verify_waveforms.py data/dendrites/pilot01 data/dendrites/gap01 data/dendrites/proximity01
python -m pytest tests/test_waveform_study.py
```

The plan is written before any draws, even without `--plan-only`. Use the
flag to review the inputs first. This is a local computational record,
not a third-party preregistration. Reusing the command verifies finished
run hashes and runs only missing jobs. An incomplete campaign is not an
analysis set. After a hard crash confirm no process is using the campaign
before removing its stale lock; inspect any abandoned temporary folder
separately. Changing source, environment or plan requires a fresh campaign
name. Renaming a campaign does **not** make its seeds independent.

Each campaign contains `study.json` (or `control.json`), `runs.csv`,
`summary.csv` and `evidence.json`. Per-run folders contain event histories
(`trace.csv`), compressed occupancy snapshots, times, final mobile positions
and the last pre-attachment field with its own geometry and time
(`states.npz`), and metrics with runtime and file hashes (`result.json`).
The checker recomputes the final connected components rather than relying on
the solver's bridge flag. It checks aggregate budgets throughout the trace,
irreversible snapshot labels, initial and final states and output hashes.
Hashes detect accidental changes, not adversarial replacement of a manifest.

## Design and limitations

A period begins at offset + amplitude, switching to offset − amplitude
after the high fraction. Both screen periods divide the 400-step horizon;
every transition falls on the same one-step grid, avoiding a time-step
change when period changes. All arms begin high, so phase is not tested.
This exploratory range brackets the maintained amplitude and duty while
retaining both signs even at the smallest nonzero amplitude. None of the
levels is a recommended laboratory setting.

| Code | Variable | Low | High |
|---|---|---:|---:|
| A | amplitude (model V) | 3 | 7 |
| B | period (model steps) | 40 | 80 |
| C | offset (model V) | −1.5 | +1.5 |
| D | high fraction | 0.35 | 0.65 |

Each `drive_` suffix is ordered ABCD. The eight-arm half fraction uses
D = ABC in ±1 coding. Main effects are aliased with three-factor
interactions; AB = CD, AC = BD, AD = BC. Changing offset or duty also
changes mean drive, C + A(2D − 1) in original units. A separate balanced
5 V, 40-step reference and a zero-drive negative control are excluded from
contrasts. At zero drive the positive attachment threshold precludes deposition
by construction. Each arm uses distinct seeds. The short-gap variant lengthens
the wires from 10 to 25 cells on the same 61 × 41 domain, reducing the gap
from 41 to 11 and scaling 500 aggregates to 482 to approximate the same
initial fluid occupancy. This also changes exposed electrode area.

**Primary endpoint:** first face contact by H = 400. Stop at contact, or
administratively right-censor at H. Do not code failures as non-events.
The exact 95% Clopper–Pearson interval applies separately to each condition.
The restricted mean time is the sample mean of min(T,H), including censored
runs; it is not a mean among successes. A flat survival curve through H
says nothing about eventual contact. The empirical survival table includes
events at H before censoring. Ties use the risk set just before the event.

**Secondary endpoints:** signed area asymmetry (left − right)/(left + right),
axial reach by electrode, minimum four-neighbour gap, count per elapsed step,
first deposition, time since last deposition, and projected deposit geometry.
The radius of gyration is the root trace of the population covariance of both
deposits' pixel centres. Anisotropy is the eigenvalue difference divided by
their sum. Both include separation between fronts and are not single-branch
measures. Empty shape statistics, zero-denominator ratios and unobserved
first deposition remain missing. Same-owner degree includes adjacent wire
cells, but terminal (one neighbour) and high-degree (three or four) counts
only include deposit pixels. These are not skeleton branch counts; thick
regions also contribute. Endpoints measured at contact can precede H, so
a smaller terminal deposit need not imply slower growth.

`contrasts.csv` uses equal arm weights ±1/4. Risk contrasts bound the
linear combination of eight Bonferroni-adjusted exact intervals. Other
contrast intervals use independent within-arm variances and a Welch
approximation, not multiplicity-adjusted confirmatory tests. No continuous
interval is reported with one realization per arm or zero estimated variance.
An undefined arm response suppresses its whole contrast. No pooled single
probability is inferred across unequal settings.

## Separate controls and replication

The proximity assay keeps the nominal waveform, compares 11 versus 5 open
cells and uses 25 versus 28 cells per wire and 482 versus 478 aggregates.
Ten independent seed pairs (600000–600009) use the same seed within each
pair. The mapped initial particle positions and later random trajectories
need not coincide. The prespecified contrast is risk at gap 5 minus risk
at gap 11, with a two-sided exact McNemar test conditional on discordant
pairs (α = 0.05). Restricted mean differences are descriptive. This
deliberately favourable geometry tests the detection endpoint; it neither
estimates reference-gap risk nor isolates a pure gap effect.

Additional stages, each under a new campaign name:

- `legacy --replicates 10`: historical upwind periods 20, 40, 80 and seeds
  42–51, 52–61, 62–71. The shortest period forces a smaller integration
  interval. Do not interpret this replay as a pure period contrast.
- `reference --replicates 30`: exponential reference, seeds 100000–100029.
- `screen` and `short-gap`: repeat with more seeds in arm blocks of 1000
  starting at 200000 and 300000. Replicate zero is the pilot, not new data.
- `confirmation --replicates 30`: independent 3, 5 and 7 V arms at nominal
  period, zero offset and 50% duty; seed blocks starting at 400000.
- `refinement --replicates 30`: those three amplitudes crossed with
  integration caps 1, 0.5 and 0.25 using separate seed blocks from 500000.
  Compare distributions, not pathwise agreement. This does not assess
  spatial convergence. At 0/30 the two-sided exact 95% upper limit is
  still about 11.6%; rare events need larger studies.

These stage names are values of `--stage`, not claims of completed runs.
The solver has no calibrated time, mass or length mapping. Confidence
intervals describe model draws only, not systematic or laboratory uncertainty.
