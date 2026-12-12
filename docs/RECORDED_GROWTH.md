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
