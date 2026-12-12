# Study checkpoint

## Baseline execution

- Baseline: cfb78280b268f627df7dcaa0abfa6daf5fbc4058 (upstream main at study start).
- Machine: Samsung Windows / Ubuntu 26.04.1 WSL2, 8 logical cores, 7.5 GiB RAM;
  324 GB free on Windows host at setup; no NVIDIA tool or Blender on this shell.
- Virtual environment: CPython 3.14.4; editable development install via uv.
- Baseline smoke/regression: 335 Python tests passed, 36 warnings, 79% total
  line coverage, 70.50 s test duration. See verification.log for warnings.
- Reference panel registered in PROTOCOL.md. The first 60 run attempts use
  each of 30 seeds with both discretizations. Runs persist as separate atomic
  checkpoints, with recorded configuration, baseline commit and status.
- Output outside Git: ~/pedot-study-runs/00-baseline. Inspect panel.log and
  panel/summary.json before attempting another run. Check process listed in
  panel.pid and the saved summary before resuming. Never launch a duplicate.

## Next executable steps

1. Check the 60 reference results and inspect occupancy, mass and endpoint
   statistics. Capture package versions and exact solver revision in metadata.
2. Review independent numerical, evidence, waveform, rendering, volume and
   studio work. Keep each patch isolated until tests pass. Do not merge main.
3. Run a preregistered waveform screen; also run the signed-offset comparison
   to the appropriate published morphology measurements. Use new seeds for
   confirmation; never reuse failed or censored runs as confirmed contacts.
4. Figure and manuscript data should be reproducible from verified records.
   Keep publication and showcase deployment separate from software PRs.

## Source-facing pilot

A separate signed-offset protocol is in OFFSET_CHECK.md. Samsung is running
60 checks across ten offset settings and six seed blocks under
~/pedot-study-runs/01-offset, with log and PID alongside the rows. This does
not estimate experimental bridge probability. Confirm condition/endpoint
compatibility before interpreting any agreement.

Fresh CLI seed-42 replay confirmed 188 deposited (111 driven, 77 ground),
312 mobile, 27 intervening cells and no bridge; inventory error zero.

## Completed reference panel

All 60 planned runs completed (0 failures). Neither solver bridged in
30 seeds. The two-sided exact 95% interval is 0 to 0.1157033 separately for
each discretization; restricted mean is 400 model steps. No experimental
bridging bound follows. Median deposited counts: 186.5 (exponential) and
205 (upwind). Median remaining gaps: 25.5 and 24 cells. Inventory error
zero in every run; maximum field residual was 2.23e-14 V or lower.
Median wall time per simulation 2.14 and 2.30 seconds in panel environment.
Four browser-script tests also passed (node --test tests/test_live_view.js).
