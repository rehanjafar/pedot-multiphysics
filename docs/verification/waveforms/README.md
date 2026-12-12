# Waveform pilots: 40 model runs, 30 unique seeds

[Study design and commands](../../WAVEFORM_STUDY.md). Solver baseline:
`cfb78280b268f627df7dcaa0abfa6daf5fbc4058` plus the study module. The
same source fingerprint is recorded in each local plan. These are
exploratory simulation observations, **not** physical predictions.

| Campaign | Runs | Initial gap (cells) | Solver time (s) | Contacts by step 400 |
|---|---:|---:|---:|---:|
| pilot01 | 10 distinct conditions | 41 | 36.97 | none |
| gap01 | 10 distinct conditions | 11 | 36.54 | none |
| proximity01 | 10 matched pairs | 5 and 11 | 80.74 | none |

In the first two campaigns each condition was sampled only once. The
two-sided exact 95% interval per arm is [0, 0.975], so a pooled risk or a
claim of no waveform effect would be misleading. The zero-drive controls
deposited nothing. In the eight factorial arms the deposit count ranged
from 168 to 285 cells (gap 41) and 207 to 311 cells (gap 11). The 7 V
minus 3 V contrasts were +47.75 and +65.0 cells, respectively. In contrast,
the 80 minus 40 step period contrasts changed sign (+16.75, −9.5).
Increasing the offset from −1.5 to +1.5 V changed the signed left–right
area imbalance by +0.706 and +0.682. These are contrasts of observed
arm means: stochastic variation and three-factor interactions remain
unresolved. Repeat with independent seeds before drawing conclusions.

In the separate proximity assay, each initial gap yielded 0/10 contacts
(exact 95% interval [0, 0.3085]) and a restricted mean time of 400
model steps. No discordant pairs means the exact test has no information
about a difference, not that the two risks are equivalent. The final
minimum gap averaged 1.8 cells from an initial 5 versus 3.9 from 11.
Five of the ten narrowest trials left just one intervening cell, despite
190–236 aggregates still mobile in those five runs. Global depletion
alone does not explain these endpoints. Availability **at** a potential
contact site, activation and transport deserve a separate test.

All 40 runs conserved inventory at every recorded step. Final four-connected
component labels agreed with first-contact flags. Maximum reported
Laplace residual was 3.50 × 10⁻¹⁴ or less. Solver timings exclude export
and are illustrative, not controlled benchmarks. The tables and plan
manifests here omit per-run archives; rerun into a fresh data directory
to generate those files. Timestamps, hardware and wall times will differ.
