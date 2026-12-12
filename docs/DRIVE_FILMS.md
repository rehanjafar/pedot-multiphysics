# Electrical drive and growth: eight recorded views

Use the rendering dependencies in [Recorded growth](RECORDED_GROWTH.md) and
FFmpeg with libx264. These views consume direct-wire-volume-v1 archives; only the
optional recording step needs the volumetric solver. In a fresh output directory:

```sh
record () {
  printf '{"steps":100,"n_particles":%s,"seed":%s,"amplitude_V":%s}\n' "$2" "$3" "$4" > "$1.json"
  python -m pedot_sim.volume "$1" --config "$1.json"
}
record base 180 42 5
record lower 180 42 2.5
record more 360 42 5
record other 180 43 5
for m in potential field phase mobile sections; do
  python -m pedot_sim.drive_films "$m" "film-$m" base
done
python -m pedot_sim.drive_films amplitude film-amplitude base lower
python -m pedot_sim.drive_films inventory film-inventory base more
python -m pedot_sim.drive_films diversity film-diversity base other
```

The reference geometry is 17 × 11 × 7, with a nine-cell initial gap. The
bipolar drive has period 40 model steps, 50% duty and zero offset. Geometry
and time are uncalibrated. Each movie is 1280 × 720 at 24 fps. At 216 uniformly
spaced playback points the renderer holds the last eligible recorded sample,
then adds 24 terminal frames. Every frame maps to an archive index in the
output manifest. The playback clock is not physical time.

## What to look for

- **potential**: conductor outlines on a central XY slice. The symmetric
  voltage scale stays fixed as polarity changes. Potential is solved at each
  interval midpoint on the geometry at its start, never on the updated state.
- **field**: equal-length arrows show only the XY direction of −∇V at fluid
  sites above a projected magnitude of 1e−12 V/cell. Differences are centered
  internally and one-sided at boundaries. These are not velocities; the
  out-of-plane component is omitted.
- **phase**: compare the recorded drive against cumulative attachments by
  conductor, counted at interval start. The final update has no subsequent
  field solve and is absent from this view and the two field views above.
- **mobile**: cyan dots mark occupied sites, not tracked identities. Objects
  can enter or leave the section. Gold denotes initial wires; blue and violet
  mark deposits on driven and grounded conductors, respectively.
- **sections**: XY and XZ cuts intersect along the cyan transect. A branch
  can leave the plane and reappear. A projected overlap is not a contact.
- **amplitude**, **inventory**, **diversity**: matched central XY sections;
  counts and minimum gaps use the whole volume. Only one configured variable
  can change, and both observation grids must match. Changing seed illustrates
  stochastic dispersion. Even matching seeds need not keep random draws
  synchronized after paths diverge. Do not discard early contacts to create
  a matched statistical sample.

These are selected examples, not estimates of effect size, bridge probability
or conductivity. Use the complete replicated experiment for inference.
