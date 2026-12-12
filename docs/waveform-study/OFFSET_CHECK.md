# Sign-only comparison with published offset experiments

Prespecified before simulation. Compare ten nonzero offsets in Janzakova
et al. (2021), Fig. 3d (DOI 10.1038/s41467-021-27274-9). The published
signal wire is the driven wire. The published observable here is signed
imbalance (signal area minus ground area, divided by their sum) at
selected electrical-contact endpoints. All ten observed signs match
offset polarity. This comparison is separate from calibration.

Use the same six simulator seeds (8731 through 8736) at each offset; pairing
controls for initial particle arrangement and does not make 60 independent
replicates for cross-offset inference. All other example settings fixed.
The simulation period of 40 model steps does not represent the laboratory's
80 Hz; 5 V peak and 0.5 duty match the stated settings, not physical
electron transfer equivalence. The 400-step model endpoint is not the
lab contact endpoint. Report separate all-run and model-contact panels;
do not invent comparable timings or silently substitute model horizon
endpoints for electrical contacts. No post hoc seed exclusions. Treat a
zero deposit or exact balance as no directional signal.

Run from the root using the installed virtual environment:
`python scripts/run_offset_check.py --output /path/to/fresh-directory`.
