# What the experimental record can test

The direct-wire question is whether the electrical drive changes **shape**, **growth rate** and **probability of connection**. Published data support a directional shape check. The same data do not identify the probability that a new wire pair will connect by a deadline. The [evidence matrix](EVIDENCE_MATRIX.md) separates these claims from numerical verification.

![Published signal-minus-ground projected area imbalance during growth and at contact](offset_asymmetry.svg)

**Figure E1 · An offset changes which wire carries more projected area.**
Janzakova et al. (2021), [Fig. 3c,d](https://pmc.ncbi.nlm.nih.gov/articles/PMC8617192/), reanalysed from [source v1](https://doi.org/10.6084/m9.figshare.16814710.v1), [CC BY 4.0 and changes](ATTRIBUTION.md). Two 25 µm gold wires, 240 µm gap, 20 µL aqueous drop with EDOT and benzoquinone at 10 mM each and NaPSS at 1 mM. The signal wire switched between offset ± 5 V at 80 Hz and 50% duty; the other wire was grounded. Panel a connects recorded [time samples](offset_traces.csv) within each condition. Dashes/squares indicate negative offsets, solid lines/circles positive offsets. The end symbols and [panel b points](offset_endpoints.csv) describe the same conditions; they are not replicate samples. Imbalance is (signal area − ground area)/(signal area + ground area). The ten initial empty frames and seven negative-area frames lack a usable ratio. No uncertainty across growth replicates can be inferred.

## Reproduce the source audit

From the repository root after installing the project with dev dependencies, use a **new** output directory:

~~~sh
curl -fL https://ndownloader.figshare.com/files/31090411 -o dataset.csv
python docs/research/offset_evidence.py dataset.csv data/comparisons/offset-v1
python -m pytest -q tests/test_offset_evidence.py
~~~

The script checks the original bytes before extraction, rederives all six pre-existing tables, compares their hashes against the installed copy, exports two offset tables, draws E1 as PDF, SVG and 450 dpi PNG, and records hashes and versions in a manifest. Matplotlib and font versions can change rendered bytes. The numerical CSVs are the reference, not a screenshot. Reference generation used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8 on Linux. See the [reference manifest](reference_manifest.json); its paths are relative to the generated directory. The raw source is downloaded separately. The audit script does not change packaged data or fit a model.

[Figshare v1 file metadata](https://api.figshare.com/v2/articles/16814710/versions/1) identifies dataset.csv, 2,608,639 bytes, MD5 aafa210eee5ddfa4f44a48cf656623c1. Downloaded SHA-256: 3a6dac6f58120cf5c05469952846da6718f72ddaac8cbc049d5cbec1070129fc. The Figshare API license field was empty on inspection; the [version-specific DataCite record](https://api.datacite.org/dois/10.6084/m9.figshare.16814710.v1) explicitly lists CC BY 4.0. Source rows and columns below are one-based.

### Findings that change how the data should be used

- **Offset.** Fig. 3c, rows 804–887, contains 621 paired signal/ground area observations over ten conditions. The original formatted ratio column includes strings such as French dates. Derive the contrast directly from the two areas. Preserve the negative ground measurements at +1 V from 3 through 21 s as flagged values; do not reinterpret them as negative physical material or silently clip them. Fig. 3d, rows 890–899, lists one endpoint per condition. All ten endpoint times match the last corresponding Fig. 3c samples. The signs of all ten endpoint contrasts follow the offsets. The magnitude at −0.6 V (0.6063) exceeds that at −1 V (0.4187), so a strictly monotonic magnitude law is not supported by these rows.
- **Scale discrepancy.** Both headers report mm², yet the 20 ratios of Fig. 3d area to final Fig. 3c area span 3.84159977–3.84160019. No correction has been applied. The normalized contrasts differ by at most 4.64 × 10⁻⁸, as expected if a common scale cancels. Resolve the pixel calibration and processing history before using these absolute areas jointly. These panels are not independent validation sets.
- **Amplitude.** At 80 Hz, 50% duty and zero offset, all seven Fig. 2f traces extend beyond the Fig. 2h contact times. Five have a sample exactly at contact with matching area; the 5 and 6.5 V traces have no sample at the tabulated contact time. Use the endpoint table, not the last frame. Reported contact area increases from 0.003432143 to 0.038436735 mm² between 3.5 and 6.5 V. Completion times across the seven increasing amplitudes are 423, 351, 174, 178, 225, 249 and 206 s. Greater endpoint area does not establish faster bridging.
- **Frequency.** At 5 V peak, 50% duty and zero offset, Fig. 4b has 12 endpoints. The 10 Hz area is zero despite a reported 900 s completion and nonzero branching; retain and flag. The times at 400, 640, 850 and 950 Hz are 57, 105, 45 and 240 s. Neither a monotone model nor an optimum follows from these individual observations.
- **Other channels.** Six within-image branch samples quantify spatial variation, not six trials. The 183 impedance rows concern three samples in NaPSS after growth. The 1,254 first-cycle voltammetry rows reflect three solutions and a reference electrode. Neither measures the lattice potential or an aggregate flux. The remaining bundled rows are 672 growth samples and 7 + 12 + 10 morphology rows. All 2,138 bundled rows rederived byte-for-byte by table. The 621 additional time rows must not be added to an experimental sample count.

## Comparison protocol

1. **Define the event.** In the simulator use first orthogonal contact of opposite conducting labels; in imaging, define first contact under a registered segmentation/connectivity rule. Confirm conduction independently by a predeclared electrical threshold and duration derived from blank noise and instrument limits. Record both timestamps. A projection overlap, a topological link and a measured current are different endpoints.
2. **Keep the direction fixed.** Positive imbalance means more material on the driven signal electrode, implemented as label 1 minus label 2, excluding initial wire cells. For each of ±0.1, ±0.2, ±0.4, ±0.6 and ±1 V, report all run endpoints and separately the distribution among genuine contacts. No contact means the contact-conditioned estimate is unavailable. A fixed-horizon sign comparison is a descriptive stress test only. Never identify model periods with Hz by name. At zero deposition the ratio is missing; report its count and retain the run in the event denominator.
3. **Avoid statistical leakage.** The published curves have already informed the question and cannot become blind validation data. Register prospective independent growth attempts, including failures, with immutable specimen, batch, condition and protocol IDs. A condition comprises geometry, chemistry, temperature, amplitude, offset, waveform, duty and frequency, excluding outcome. Use fresh preparations, randomize order within the acquisition plan and separate train and test batches. Hold out whole conditions, including both signs of selected offset magnitudes, before fitting. Do not split frames, branches, panels or repeated measurements from the same preparation. Lock hashes of the protocol, split, model and forecasts before revealing outcomes.
4. **Acquire the missing mapping.** Record calibrated length per pixel, electrode masks, uncertainty in the gap, temperature, droplet volume, evaporation control, synchronized terminal waveform/current, frame times, chemistry, focus and repeat segmentations. Establish transport and time scales independently; an apparent agreement in aspect ratio cannot set both. Measure diffusivity and mobility of the relevant mobile species, or explicitly retain effective parameters. Use paired masks at common physical times for area error and both wire fronts, and sensitivity to pixel scale and segmentation. A speed based on gap divided by contact time is not the instantaneous tip velocity.
5. **Estimate uncertainty.** Choose replication based on an uncertainty target before confirming a regime. For example, a 95% Wilson half-width near 0.10 at a probability near 0.5 takes about 93 independent attempts per condition; 30 only gives about 0.17. Use batch-level resampling where correlated, condition-wise counts and confidence intervals, and report missing observations. For mixed follow-up use a predeclared survival analysis and its assumptions; do not label an interrupted run a failure. At fixed full follow-up report restricted mean time as the mean of the minimum of first contact and horizon.
6. **Fit only if identifiable.** Use independent measurements to bound parameters. For the event alone a candidate training loss is the average squared probability error, averaged within conditions then across them. Use multiple simulation seeds per condition and report Monte Carlo error separately. Check whether profiles are flat or confounded across mobility, diffusion and attachment; freeze weakly identified terms or withhold predictions. Test on fresh conditions once, against a pooled training prevalence and a specified simple drive-only model. Report uncertainty in the score difference by independent batch when enough batches exist. An improvement on a training sweep does not establish predictive validity.

### Scoring locked laboratory forecasts

One record per independent attempt. Prepare two UTF-8 CSVs with exact headers:

~~~text
attempt_id,condition_id,batch_id,protocol_id,split,horizon_s,elapsed_s,contact
condition_id,protocol_id,horizon_s,probability
~~~

Use train/test for split, 1 for observed contact and 0 for a known noncontact **through** the common horizon. Use the actual time of first contact or the horizon. A protocol ID must identify one event criterion and observation design. The second file contains exactly one probability for each test condition. The analyst must verify IDs, physical mapping and forecast provenance externally; the scorer can detect reused IDs, not relabelled duplicates. It does not fit parameters, establish independence or verify when forecasts were made.

~~~sh
python docs/research/compare_contacts.py attempts.csv forecasts.csv > scores.json
~~~

This reports condition-balanced binary Brier loss (lower is better), the pooled training-prevalence baseline scored on the same test groups, per-condition counts and SHA-256 inputs. It rejects mixed protocols or horizons, duplicate attempts or forecasts, overlapping train/test batches or conditions, invalid probabilities, unresolved early censoring and missing predictions. It is tested on synthetic fixtures. No laboratory forecasts, fit, model-to-seconds calibration or held-out validation are claimed.
