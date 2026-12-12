# Does the electric field follow a changing conductor?

**Scope.** These are numerical checks of the direct-wire model, not experimental
validation. The separate fixed-strip benchmark uses feeder reservoirs and a
different interfacial law. Do not carry its time, mass or energy units over to
the wire model. Baseline: `cfb78280b268f627df7dcaa0abfa6daf5fbc4058`.

## Repeat the checks

From the checkout root, with the development dependencies installed:

```sh
python -m pytest tests/test_network_checks.py tests/test_dendrite_transport.py
python -m pedot_sim.network_checks
python scripts/check_wire_field.py > wire-fields.json
```

The first command tests the solver and edge rates; the second prints the
spatial-refinement table. The third repeats the two seed-42 examples and
exports every field balance, exact input, hashes, timings and software versions.
The field at interval midpoint is solved on *pre-attachment* cells. Always pair
`potential_V` with `potential_owner`, not the final `owner`. At a short there
is no solution for distinct prescribed potentials. The last attachment batch
is retained, with no fictitious post-contact field.

## What is being solved

The 61 × 41 box contains two horizontal wires, each 10 × 3 cells, separated by
41 empty columns. Initially 500 aggregates occupy distinct fluid cells sampled
uniformly without replacement. Missing exterior edges insulate the box. Every
free node satisfies ∑ⱼ(Vᵢ − Vⱼ) = 0 over orthogonal neighbours. The left
network is held at the applied drive and the right at zero. A unit solve scales
linearly with the drive until geometry changes. Each new deposit joins the
Dirichlet set before the next solve. These are ideal conductors; no bulk
polymer resistance, interfacial capacitance or compensating reaction is fitted.

The maintained drive switches between +5 and −5 V every 20 model steps over
400 steps. More generally the levels are offset ± amplitude. Duty is the
fraction spent at the upper level, which is not necessarily positive. A
nonzero mean, offset + amplitude × (2 duty − 1), can arise from either
asymmetry. Equal means do **not** imply equivalent growth: the attachment
threshold acts on instantaneous local drops, and growth is irreversible.
Drive edges split the time grid before midpoint sampling. Full phases at or
below the endpoint tolerance (32 machine epsilons times the horizon) now
fail rather than silently disappearing. For example, duty 1e−14 at period
40 previously moved the initial endpoint to 4e−13. The two-million-interval
limit is checked both before allocation and after adding drive edges.

With unit cell spacing, the edge bias is −z μ ΔV. Its ratio to D is the
signed edge Péclet number when D > 0. For the maintained parameters
μ = 0.5 cell²/(V step), D = 0.15 cell²/step and z = −1, this is
3.333… × ΔV/V, **not** 3.333… times the terminal voltage at every edge.
The fitted rates impose local detailed balance before exclusion or reactions;
the legacy upwind rates do not. Hops are randomly ordered, with move
probabilities capped by subcycling to ≤0.8 per substep. Walls, conductors
and occupied destinations reject moves. Attachment at an eligible face
(metal minus solution > 0.02 V) uses a per-step probability 0.25, i.e.
hazard k = −ln(0.75) ≈ 0.28768 per model step. The ratio k a²/D ≈ 1.918
at a = 1 cell measures attachment versus diffusion **while eligible**, not
a measured surface Damköhler number. The finite interval batches simultaneous
events on frozen geometry. Subcycling transport alone does not converge this
splitting or eliminate four-neighbour anisotropy.

## Independent budgets

For each undirected face, accumulate its voltage difference with opposite
signs at the two endpoints. This calculation does not call the sparse
operator. Interior sums should vanish; sums over driven and grounded cells
should cancel. Multiplying the nodal equations by voltage and summing gives
∑edges (Vᵢ − Vⱼ)² = Vdrive × driven flux. The flux is a sum of drops in volts
at unit edge weight; the squared-drop identity is in V², **not** electrical
power. These checks cannot establish electrochemical charge conservation.

Both schemes were run with the configuration above. Maxima cover the initial
field and all 400 interval fields per scheme. No bridge occurred in either run.

| Scheme | Deposited / mobile | Final gap (cells) | Max fluid imbalance (V) | Max terminal mismatch (V) | Max work error (V²) |
|---|---:|---:|---:|---:|---:|
| Exponential | 188 / 312 | 27 | 1.69e−14 | 5.15e−13 | 1.79e−12 |
| Upwind | 229 / 271 | 20 | 1.87e−14 | 4.62e−13 | 1.64e−12 |

The magnitude of the driven flux started at 3.332 V in both examples and
reached 5.692 V and 6.755 V respectively. The conductor geometry changed
the field even though the absolute applied voltage was fixed. The two
trajectories do not estimate a scheme effect or a physical current.
The [historical 30 runs](VERIFICATION_RESULTS.md#direct-wire-execution-evidence)
are upwind only. No observed contact in 10 runs per period still allows a
Wilson upper 95% bound near 0.278 for each period.

## Spatial and temporal checks

Parallel full-height electrodes produce a linear voltage profile and total
driven flux ny × Vdrive / (nx − 1), including negative and zero voltage.
For a nontrivial refinement test the same sparse solve instead uses a
manufactured side trace on the unit square:
V(x,y) = cos(πy) sinh(π(1−x)) / sinh(π) volts. The side nodes are at x = 0,1;
transverse cell centres are at (j+½)/n, consistent with insulating top and
bottom faces. The nonuniform left trace is a mathematical test, not a metal
electrode. Error is the maximum absolute nodal difference from the exact
harmonic solution. Order is log₂(previous error/current error) on doubling n.

| Intervals n | Max error (V) | Observed order |
|---:|---:|---:|
| 8 | 4.23944e−3 | — |
| 16 | 1.10350e−3 | 1.942 |
| 32 | 2.77627e−4 | 1.991 |
| 64 | 6.96062e−5 | 1.996 |

The smooth field converges at approximately second order. This is not an
order estimate for irregular growing wire tips. The independent two-state
test checks the first-order weak time discretization of a single reflecting
walker under constant bias against its exact transient, with 16 to 128
intervals. It does not check coupled morphology convergence. A separate
partial-cycle test integrates the applied waveform over 9 steps at period
4.2, duty 0.37, amplitude 3 V and offset −0.2 V across three step sizes.
A fully occupied small-box test exercises both polarities and terminates at
first four-neighbour contact; it is a stress test, not a naturalistic regime.

## Cost and limits

On Linux x86-64, Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, profiling the
reference exponential run showed 151 assemblies of the same empty-box
Laplacian taking 1.144 s of 4.046 s profiled. Only this sparse shape stencil
is now reused (two shapes maximum); fixed masks, reduced matrices, right-hand
sides and solutions are rebuilt for each changed geometry. The stencil stores
O(nx × ny) entries. Sparse factorization cost depends on fill-in; aggregate
loops also scale with mobile population and subcycling.

For three unprofiled seed-42 calls to `simulate_dendrites(DendriteConfig())`
per revision, single-threaded BLAS, excluding rendering and exports, elapsed
seconds were 3.830/3.707/3.537 before and 2.334/2.357/2.504 after. Median
elapsed time fell by 36% on this host. All seven returned array fields matched
exactly, including snapshots, both ownership arrays used for field and final
geometry, and mobile positions. Repeats measured runtime, not stochastic
replication. Timings reflect a shared machine and are not a throughput guarantee.
