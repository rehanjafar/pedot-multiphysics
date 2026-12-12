# Amplitude and contact in a confined lattice

At intermediate loading, increasing the amplitude from 3 to 7 model volts
**reduced the observed frequency of first contact**, even though more
material deposited early. This result replicated on independent seeds at
three integration caps. It is specific to this small-domain assay. Neither a
real PEDOT voltage recommendation nor a spatial continuum limit follows.

![Contact estimates and unbridged survival by loading](inventory-contact.svg)

**Figure.** A: probability of first face contact by 400 model steps, with
30 independent runs per arm. Labels are counts, vertical bars are two-sided
95% Clopper–Pearson intervals. B: fresh seeds at 47 aggregates, with three
caps on the integration interval. C–E: fraction still unbridged over time
in the initial inventory screen. Remaining trials are right-censored at
400. Blue circles and solid curves denote 3 V; orange squares and dashed
curves denote 7 V. The values are waveform amplitudes, not peak-to-peak
voltages. Numerical contact is not a measured conductance.

## What was changed

The direct-wire grid here is 13 × 9 cells, with two 4 × 3 electrodes,
five intervening cells and 93 available fluid cells. Relative to the
61 × 41 reference, this changes geometry and confinement; it is not a
mesh refinement. Inventory levels 19, 47 and 74 correspond to approximately
20%, 51% and 80% initial occupancy. In particular 74 is a crowded exclusion
model, not an experimentally justified concentration. No initial deposit
was supplied. All arms retain the standard 40-step period, 50% duty,
zero offset, effective negative charge, 0.25 attachment probability per
model step, 0.02 V activation threshold, exponential transport and the
same four-neighbour stopping criterion. All drives start positive.

The first plan used seeds 700000 + 1000i + r (inventory ascending,
then amplitude ascending). The second used 800000 + 1000i + r (integration
cap descending, then amplitude ascending), with arm i = 0…5, replicate
r = 0…29. The second cohort targeted the intermediate arm **after**
the initial screen, but its plan and test were fixed before new outcomes.
There are 360 unique random seeds. The two sets of three comparisons use
separate Bonferroni corrections within each family; inference is not
adjusted across all exploratory analyses in the broader project.

| Campaign | Inventory | Cap | 3 V contacts | 7 V contacts | Risk difference, 7 − 3 V | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 19 | 1 | 1/30 | 0/30 | −3.3 pp | 1 |
| Initial | 47 | 1 | 11/30 | 0/30 | −36.7 pp | 0.000956 |
| Initial | 74 | 1 | 30/30 | 28/30 | −6.7 pp | 1 |
| Replication | 47 | 1 | 9/30 | 0/30 | −30.0 pp | 0.00581 |
| Replication | 47 | 0.5 | 14/30 | 1/30 | −43.3 pp | 0.000510 |
| Replication | 47 | 0.25 | 14/30 | 2/30 | −40.0 pp | 0.00273 |

Each p-value is from a two-sided Fisher exact test multiplied by three
and capped at one. No significance at low or high loading does not imply
equivalence. No formal interaction test was specified. At the finest cap,
3 V contact risk was 46.7% (exact 95% CI 28.3–65.7%) versus 6.7%
(0.8–22.1%) at 7 V. Restricted mean waiting time through 400 was 226.9 vs
375.0 steps. With finite seed counts, these data support persistence of
the direction across tested caps, not demonstrated numerical convergence.

**Exploratory kinetics.** The step-10 comparison was chosen after looking
at contact times. All 240 intermediate-loading trajectories were still
unbridged at that time. Mean deposited cell counts at 3 vs 7 V were 15.37
vs 20.63 initially, then 14.77 vs 19.77, 14.97 vs 19.73 and 16.53 vs
21.33 at caps 1, 0.5 and 0.25. Thus more early deposition did not imply a
greater chance of spanning the gap. Early sequestration on the first active
wire, local depletion and transport bias are possible explanations, not
measured causes. The effect should be retested with reversed initial
polarity, local particle and activation histories, and larger geometries.

## Reproduction and evidence

From an editable installation at the repository root:

```sh
python experiments/inventory_probe.py --campaign inventory01
python experiments/inventory_probe.py --campaign inventory_dt01 --refine
python experiments/analyze_waveforms.py data/dendrites/inventory01
python experiments/analyze_waveforms.py data/dendrites/inventory_dt01
python experiments/early_inventory.py data/dendrites/inventory01 data/dendrites/inventory_dt01
python experiments/plot_inventory.py data/dendrites/inventory01/runs.csv data/dendrites/inventory_dt01/runs.csv data/reports/inventory
python -m pytest tests/test_inventory_probe.py
```

Use `--plan-only` on either simulation command to inspect the full design
before sampling. The initial script is preserved at commit `3c9264c`; the
replication at `2047b79` adds the cap selection. Use a new output directory
when changing script versions, as the plan binds the script hash.
The plot can also be drawn directly from the committed **runs.csv** tables
under [inventory01](inventory01/) and [inventory_dt01](inventory_dt01/).
The tables include all configurations, per-run outcome metrics and timings.
Compact protocol files retain the full plan digests; the original full plans
and raw lattice arrays are stored separately. Each run has a state archive
and full time series, independently checked for hashes, mass inventory,
first contact, connectivity and censoring. Total solver time was 18.08 s
and 50.83 s respectively on one Linux host; maximum reported Laplace
residual was below 1.02 × 10⁻¹⁴. These are not performance benchmarks.
