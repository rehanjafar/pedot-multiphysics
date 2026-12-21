# A three-dimensional direct-wire reference

This is a **volumetric, uncalibrated** model of charged aggregate growth. The
electric field, walker motion, attachment and first contact all depend on the
third coordinate. The existing planar solver and its illustrative depth views
are unchanged. This implementation is for small reference problems, not a
replacement for a validated electrochemical model.

## Run and reproduce

From an installed checkout (Python 3.11 or newer), use a new destination for
each command:

```sh
python -m pedot_sim.volume data/dendrites/volume-demo
python -m pytest tests/test_volume.py
python docs/volume/replay.py data/dendrites/contact --row 38
python docs/volume/replay.py data/dendrites/volume-screen
```

The first command runs the default seed 42. The third replays the one
short-gap contact example below; the fourth reproduces **all** rows of
[the exploratory screen](volume/exploratory.csv). The replay checks summary
counts, face-connected components and inventory, and reports whether the
compressed bytes match. Different numerical libraries and compression
implementations may affect byte equality; equal summaries alone do not
guarantee identical paths. To run another case, pass `--config case.json`
with overrides such as `{"wire_length":6,"n_particles":360,"steps":100,"seed":54}`.

## Discrete model

The box has unit cubic voxels. The default 17 × 11 × 7 box (x, y, z) holds
two opposed 4 × 3 × 3 conducting prisms touching the x end walls. The left
is at offset plus or minus amplitude, the right at zero. A 40-step period
starts with the positive phase; duty is 0.5, offset 0 V, amplitude 5 V.
These are model driving voltages, not an inferred interfacial overpotential.
180 walkers are sampled uniformly without replacement from fluid voxels.

* The six-face graph Laplacian has a diagonal equal to the number of in-box
  neighbours and −1 per edge. Omitted exterior edges impose insulation. A
  sparse direct solve with Dirichlet conductor values yields the unit field,
  recomputed after geometry changes and scaled by the signed drive. The
  archive reports the scaled infinity norm of the free-row unit-solve residual.
* Each directed fluid hop uses the planar exponentially fitted rate
  q(b) = b / [1 − exp(−b/D)], with b = −sign × mobility × (destination
  potential − source potential), q(0) = D and q(b) = max(b,0) for D = 0.
  Defaults: effective sign −1, mobility 0.5 cells²/(V step), D = 0.15
  cells²/step. This assumes an effective mobile aggregate, not charged EDOT.
  A random permutation updates mobile walkers sequentially each subcycle;
  blocked attempts are rejected. The sum of proposal probabilities is at
  most 0.8. This is a split, discrete-time model, not an exact event process.
* Integration intervals resolve waveform jumps and are at most one model
  step and one fortieth of the period by default. After transport, a walker
  may attach to a face neighbour when metal minus local potential exceeds
  0.02 V. The probability is 1 − (1 − 0.25)^Δt. All attachments see the
  same pre-update geometry; there is no cascade within an interval.
* The remaining gap is the minimum taxicab distance between opposite
  labels minus one. Each new voxel inherits a connected label. Face contact
  ends the simulation at the first **interval endpoint** registering contact;
  diagonal edges and corners do not conduct. The solver never assigns
  contradictory potentials to a shorted geometry. Connectivity does not
  predict a measured current, contact resistance or bridge durability.
* Every interval checks deposited plus mobile counts against the initial
  inventory. There is no chemical source, charge balance, double layer,
  exchange current or calibrated length/time conversion.

The graph has O(N) nonzeros, but sparse direct factorization can require
substantially more memory. To bound costs the simulator rejects domains over
4,096 voxels, more than 10,000 nominal time intervals before inserted jumps,
or more than four million recorded voxel-times. These are engineering guards,
not measured maximum hardware capacity. No speedup is claimed.

## Recording and interpretation

`manifest.json` is written last and includes config, units, library versions,
termination, summary and SHA-256 of `states.npz`. Load without pickle:

```python
import numpy as np
from pedot_sim.volume import surface_quads

with np.load("data/dendrites/volume-demo/states.npz", allow_pickle=False) as a:
    deposited = (a["owner"][-1] != 0) & (a["owner"][0] == 0)
    central_slice = deposited[deposited.shape[0] // 2]  # y, x
    xyz_faces = surface_quads(deposited)              # face, vertex, xyz
```

* `time`, `owner`, `mobile`, `gap`: initial and every post-update state.
  Arrays use time,z,y,x; labels 0/1/2 denote fluid/driven/grounded, including
  deposits. Mobile occupancy is boolean and does not preserve walker identity.
* `field_time`, `potential_V`, `drive_V`, `residual_V`: one entry **per
  interval**, not per state. Field i uses owner i at the interval midpoint;
  owner i+1 is the result. There is no post-contact field.
* Unit-square quads follow exposed voxel faces with outward Cartesian winding.
  No smoothing, gap filling or invented depth is applied. The deposit boundary
  count includes interfaces with initial metal and box exterior, not just
  solvent-accessible area. The ratio is boundary faces per occupied voxel;
  it is orientation sensitive. Use raw labels, never mesh intersections, for
  connectivity.

## Numerical evidence

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Linux, one BLAS thread; parent
revision `cfb78280b268f627df7dcaa0abfa6daf5fbc4058`. The default run
deposited 135 voxels with 45 walkers remaining after 60 steps. Its gap was
two cells, boundary 516 faces, and maximum scaled residual 4.11 × 10⁻¹⁴ V.
The two-dimensional limit (one z layer, 45 walkers, 23 steps) matched the
planar final labels and entire gap history at seed 42. This is one regression
case, not a distributional equivalence claim.

For a unit box, prescribe the x-end values of
u = cos(πy) cos(πz) sinh[k(1−x)] / sinh(k), k = √2 π, with insulated
lateral faces. Sample x at nodes and y,z at cell centres. The maximum
absolute errors at n = 4, 8, 12 subdivisions were 0.02174745, 0.00656068
and 0.00302160. This checks harmonic field refinement, **not** convergence
of stochastic morphologies. Tests also isolate no-wrap diffusion, signed
drift, exact face contact, no within-step cascades, cross-sectional fields,
surface winding, seed replay and archive integrity.

## Exploratory screens: a first contact, not a validated success rate

Each condition had five seeds and a 100-step horizon. All runs used the
defaults except the overrides shown. Voltages are signed square-wave
amplitudes. The pilot covers 2.5 periods, hence **60 positive and 40 negative
steps**, not a balanced endpoint. Pilot seeds 42–46 are paired within each
comparison. Means at 100 steps are shown only where all runs reached 100.

| Screen | Initial gap | Walkers | Amplitude | Mean deposited at 100 | Contact by 100 |
|---|---:|---:|---:|---:|---:|
| Pilot | 9 | 180 | 2.5 V | 141.8 | 0/5 |
| Pilot | 9 | 180 | 5 V | 160.2 | 0/5 |
| Pilot | 9 | 360 | 2.5 V | 307.8 | 0/5 |
| Pilot | 9 | 360 | 5 V | 331.2 | 0/5 |
| Positive only | 9 | 360 | 5 V | 306.4 | 0/5 |
| Positive only | 9 | 540 | 5 V | 438.0 | 0/5 |
| Short gap | 5 | 180 | 5 V | 166.4 | 0/5 |
| Short gap | 5 | 360 | 5 V | not comparable | 1/5 |

After the pilot, the positive-only screen used seeds 47–51 and a 200-step
period, with no reversal before termination. The short-gap screen then used
seeds 52–56, a 40-step period and wires six cells long. Changing wire length
also changes surface area and available fluid volume. These adaptive screens
do not isolate causal effects of gap or frequency. The 40 trials use **15
unique seeds**. Timing in the CSV includes compressed recording and can
vary with machine load.

Doubling amplitude increased mean deposited volume in both pilot pairs,
but neither pair yielded contact. In the short-gap, 360-walker condition,
seed 54 produced a six-connected path at step 26 with 185 deposited voxels.
The four other paths are right-censored at 100, giving an empirical
restricted mean of (26 + 4 × 100)/5 = 85.2 steps. The two-sided 95%
Clopper–Pearson interval is 0.0051–0.7164 for 1/5 and 0–0.5218 for
each 0/5 condition. These are descriptive, unadjusted intervals, not
confirmatory evidence. The selected contact is an illustration, **not**
a typical outcome. Independent replication, time-step sensitivity,
geometry-consistent stochastic refinement and experimental contact data
remain necessary.
