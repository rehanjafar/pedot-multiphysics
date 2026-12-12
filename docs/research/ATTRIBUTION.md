# Published reference data — CC BY 4.0

Authors: Kamila Janzakova, Ankush Kumar, Mahdi Ghazal, Anna Susloparova,
Yannick Coffinier, Fabien Alibart and Sébastien Pecqueur (2021).

*Analog programing of conducting-polymer dendritic interconnections and
control of their morphology*, Nature Communications 12, 6898.
Paper: https://doi.org/10.1038/s41467-021-27274-9
Source dataset, version 1: https://doi.org/10.6084/m9.figshare.16814710.v1
License: https://creativecommons.org/licenses/by/4.0/

These numerical subsets are distributed under **CC BY 4.0**, separately from
the repository's MIT-licensed software. Attribution, source, license and notice
of changes must accompany redistribution. No author endorsement is implied.

Changes: selected experimental and image-derived data from Figures 2a, 2f,
2h, 3d, 4b and 4c; converted square millimetres to square metres; reshaped
columns; retained first CV cycles in acquisition order; added provenance and
a quality flag for the reported zero projected area at 10 Hz. No imputation,
curve digitization, model fitting or baseline subtraction. The source's
circuit simulations and fitted circuit parameters are excluded.

`source_metadata.json` records exact source and subset SHA-256 hashes, section
sizes, units, conditions and limitations. CSV row/column provenance is one
based and references the original semicolon-delimited `dataset.csv`.

Additional transformations in this audit: selected Figure 3c signal and ground
areas in their reported mm², omitted the formatted ratio strings, retained
negative measurements with a quality flag, computed dimensionless signed area
imbalance where both areas were admissible, and compared last recorded values
with the corresponding Figure 3d contact rows. Reproduction does not imply
endorsement or agreement with the interpretation.
