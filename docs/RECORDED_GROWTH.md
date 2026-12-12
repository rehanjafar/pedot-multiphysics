# Render recorded direct-wire growth

The planar exporter reads a completed direct-wire experiment. It never advances
the solver. Use Python 3.11+ with the project installed, and FFmpeg with libx264
on PATH for movies. No GPU or network is needed to render.

From a clean checkout, after installing the project:

```sh
python -c "import json,pathlib; p=pathlib.Path('configs/example_dendrites.json'); c=json.loads(p.read_text()); c['snapshot_stride']=1; open('film-input.json','x').write(json.dumps(c))"
pedot-sim run-dendrite --config film-input.json --run-id seed42 --campaign-id reference --output-base data
python -m pedot_sim.growth_film data/dendrites/reference/seed42 film-growth --width 1920
python -m pedot_sim.growth_film data/dendrites/reference/seed42 film-age --chronology
```

Use new names for each export. A completed export has a manifest written last.
For figures alone use `--figures-only`; no video encoder is required. Available
widths: 960, 1280 (default), 1920, 3840 at 16:9. Select 24, 30 (default) or
60 fps. A 14-second film at 30 fps contains 420 frames. The first and last
frames show the exact endpoints. At uniformly spaced model-time targets the
last eligible recorded configuration is held. Check `distinct_snapshots_shown`
and the index array before drawing conclusions: a short film can skip samples.
The progress line measures the fraction of the requested horizon, not the
probability of success. Earlier termination can leave it partly unfilled.

- Growth: blue and violet refer to the driven and grounded networks. Pale
  highlights mark cells at their first stored observation. Gold marks wires.
  Bevel and illumination are illustrative and confined to occupied squares.
  The frame fits the final *occupied* extent, not the full fluid domain.
- Chronology: cyan marks later first observations and indigo earlier ones.
  With sparse snapshots this is not necessarily the exact deposition step.
- The six-panel PDF, SVG and 450 dpi PNG show the full planar domain and
  sampled histories. The NPZ gives the exact geometry, gaps, counts and times.
  See caption.txt for units and the measured outcome. The plate is the same
  for both film modes.
- The manifest records the input hashes, solver fingerprint, renderer
  fingerprint, output hashes, and frame indices. Keep the original input
  directory; hashes are for reproducibility, not authentication.

In the dense reference run (seed 42, 5 V amplitude, exponential transport,
400 steps), the 401 stored states end with 188 deposits and 312 mobile
aggregates. The gap falls from 41 to 27 cells. No bridge forms by the horizon.
This single trajectory is illustrative; no uncertainty or probability can be
inferred from the film alone.

## Genuine 3D recordings

The separate volume renderer consumes a `direct-wire-volume-v1` recording
(`states.npz` plus `manifest.json`). The recording producer is the companion
volumetric reference solver. These commands require that solver to be present
for the **recording** step; existing compatible archives render independently.

```sh
python -m pedot_sim.volume volume-reference
python -m pedot_sim.volume_film volume-reference orbit
python -c "import json; open('contact-input.json','x').write(json.dumps(dict(wire_length=6,n_particles=360,seed=54,steps=100)))"
python -m pedot_sim.volume volume-contact --config contact-input.json
python -m pedot_sim.volume_film volume-contact contact-film --contact --seconds 8 --width 1920
```

The 3D reader checks archive digest, monotone time, occupancy, inventory,
irreversibility, six-neighbour gaps and stopping conditions. Only the outside
faces of occupied voxels enter the orbit. The orthographic camera moves between
recorded states. Lighting and edge highlights are illustrative. Projected
overlap does not imply contact. The reported gap uses the 3D owner field.

`--contact` rejects non-bridging simulations. For a bridge, it chooses the
first contact pair in x, then y, then z face order, breaking ties in array
order. The slice is fixed retrospectively at that plane for the entire film.
The marked pair appears only at first contact. Extra hold frames occupy the
last quarter of the movie (up to two seconds); they show the terminal state,
not continuing evolution. The volume's gap can be smaller than the distance
seen in the slice. A deposit can connect through voxels outside that plane.

The seed-42 17 × 11 × 7 reference, 180 aggregates, starts with a nine-cell
gap and ends after 60 steps with 135 deposits and a two-cell gap. The second
clip is an **outcome-selected exploratory illustration**, not a forecast:
a five-cell initial gap, 360 aggregates, seed 54, step 26, 185 deposits,
face neighbours (x,y,z) = (9,4,2) and (10,4,2). Both use 5 V amplitude,
zero offset, 40-step period and 50% duty. The different gap, inventory,
seed and horizon preclude attributing their different outcomes to voltage.
Neither clip measures physical conductance or post-contact current.
