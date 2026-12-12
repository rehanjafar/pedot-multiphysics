# Electrical driving and stochastic PEDOT growth

**Question:** How do electrical driving conditions influence stochastic
PEDOT dendritic morphology, growth kinetics, and conductive bridging probability?

## Evidence and scope

The fixed-strip benchmark and direct-wire solver are distinct models. For
inference use the unchanged directly driven wire configuration traced to
`cfb78280b268f627df7dcaa0abfa6daf5fbc4058`. Its particles are effective charged
aggregates, its deposits ideal conductors, and its attachment phenomenological.
A bridge is first four-neighbour electrical contact, not a laboratory
conductance criterion. Simulated time is in model steps; frequency in hertz,
physical mass, current transients and analogue yield are not inferred.

## Baseline panel, specified before this panel is run

Replay the checked-in 61 by 41, 500-particle, 400-step, 5 V amplitude,
40-step period, 0 offset and 0.5 duty configuration. Keep all model
settings fixed except seed and declared transport scheme. Use seeds 42?71
for each scheme, exponential and historical upwind. This is a reference
panel, not a physical calibration or a new independent replication of any
historical study that used overlapping seeds. Record both schemes separately;
matched seeds are useful for comparison but not independent between schemes.

For every run record first-contact indicator, elapsed model time,
deposited/mobile counts, minimum remaining gap, field residual, elapsed
wall time and final occupancy checksum. Preserve completed, censored and
failed rows. Failures do not become non-bridges or silently disappear.
Report within-panel fractions and two-sided exact binomial 95% intervals.
With zero events in 30 runs, the upper bound is not zero. At this shared
administrative horizon and in the absence of earlier unobserved censoring,
mean restricted time to contact is the mean of the recorded event-or-horizon
times, not mean time over bridged runs alone.

## Waveform investigation

Screen amplitude, period, DC offset and duty cycle separately from the
reference panel. Consider normalized bias, drift relative to diffusion, and
the number of waveform cycles observed as candidate explanations, not
independent quantities when computed from the same factors. Include zero
drive/diffusion control and symmetric opposite-offset runs where feasible.
Keep geometry, seed inventory and attachment fixed during the waveform
screen. Treat changing horizon, gap, inventory and attachment as separate
mechanistic checks. Freeze selected comparisons and analysis before a new
seed set; report all screened combinations. Use replica-level uncertainty,
not individual snapshots as independent observations.

Use growth trajectories, deposit imbalance, remaining gap, and
pre-specified morphology measures; assess numerical sensitivity with
time-step and grid refinements and with historical upwind as a separate
discretization. Early contact changes final time: separate fixed-time
comparisons from morphology at first contact. Stop at first contact; do not
report post-short field or infer measured impedance.

## Experimental comparison

Reserve entire published conditions before fitting, if calibration is
identifiable. Compare only compatible observables. Begin with sign of
area imbalance across symmetric offsets and documented waveform context;
lack of an attempted-device denominator prevents numerical-to-experimental
bridging probability validation using that dataset alone. Use experimental
timestamps and units as published, not a mapping from lattice units.
Renderings derived from 2D states must be labeled as such.
