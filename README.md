# Reconstructing a complete intercity origin-destination matrix from sparse survey data

Code, data and result tables accompanying the article

> A. Kirste, J. Müller-Ibold, E. Stumpf, *From Survey Sparsity to Complete
> Origin-Destination Matrices: Combining Gravity Models and Machine Learning for
> German Intercity Travel Demand*, European Transport Research Review.

Institute of Aerospace Systems (ILR), RWTH Aachen University.

This repository contains the reconstructed origin-destination (OD) matrix for
the 80 largest German cities, the complete model pipeline that produces it, and
the scripts for every analysis reported in the article.

Archived at Zenodo: https://doi.org/10.5281/zenodo.23914867

## What this is

Household travel surveys cover intercity travel sparsely. In the
*Mobilität in Deutschland* (MiD) 2023 data, only 1,649 of the 6,320 directed
pairs between the 80 largest German cities carry an observation. The remaining
4,671 have to be reconstructed.

The pipeline combines three gravity specifications, Random Forest, XGBoost,
Poisson regression and Gaussian Process regression in a weighted ensemble, and
benchmarks the result against the Universal Opportunity model. Each cell of the
published matrix carries an expected error factor derived from out-of-fold
residuals, with empirically measured interval coverage.

## The dataset

`data/od_matrix_80x80.csv` holds one row per directed city pair, 6,320 rows in
total. Columns, units and the meaning of the error factors are documented in
`data/data_dictionary.md`. Read that file before using the data; the error
factor means different things for observed and for reconstructed cells, and the
`error_basis` column states which.

Reconstructed demand is published for all pairs. The number of underlying survey
records is released in bands rather than as exact counts, and the mean expansion
factor per cell is not published at all, so that no column of this dataset
reproduces a quantity of the restricted file. The same holds for every file in
`results/`. The one unavoidable exception, cells that rest on a single survey
record, is identified by `error_basis` and explained in the data dictionary.

## What is not included

The underlying MiD 2023 B2 micro-data are not part of this repository and cannot
be redistributed. The license agreement with the Federal Highway Research
Institute (BASt) permits publication of aggregated analysis results only where
no inference back to the supplied micro-data is possible. Access to the survey
data can be requested from the data provider.

Two derived files fall under the same restriction. `od_pairs.csv` carries the
exact number of survey records and the mean expansion factor behind each city
pair, and `MiD2023_Regional_Wege_no_intra.csv` is the trip table itself. Both
are withheld, which is why the published matrix reports record counts in bands.

## Reproducing the reported results

```
python -m venv .venv

# Linux, macOS
.venv/bin/pip install -r requirements.txt

# Windows
.venv\Scripts\pip install -r requirements.txt
```

The reported figures were produced with the pinned versions in
`requirements.txt` on CPython 3.13. The allocation of ensemble weight between
the two tree-based models depends on the library versions used, so a different
environment reproduces the ensemble score but not necessarily the individual
weights.

The canonical run is the one labeled "article" in `code/INDEX.md`: weights
0.4265 for XGBoost, 0.3270 for Random Forest, 0.1421 and 0.0779 for the two
gravity specifications, 0.0265 for the Gaussian Process. Those are the values
reported in the article, and `code/analysis/repro_pinned.py` reproduces them in
the pinned environment, with the comparison in `results/repro_pinned.log`. The
two other vectors listed in `code/INDEX.md` come from replays under a more
recent library set. Individual model scores agree to four decimals across all
three; only the split between XGBoost and Random Forest moves, which
`code/analysis/weight_stability.py` shows to be a flat direction of the
objective.

All scripts locate their inputs through `code/paths.py` and are run from
`code/`, for example `python analysis/pkg2_linear_metrics.py`.

The scripts fall into two groups. Most run on this repository alone: the
seven-model comparison, the linear-scale metrics, the residual analysis, the
weight-stability profile, the component ablation, and Figures 1, 4 and 7 (the
Figure 1 scripts download the Natural Earth basemap and need network access).
The rest read `od_pairs.csv` and therefore need the restricted data. They take it
from the directory named by the environment variable `MID_DIR` and stop with an
explicit message when it is absent:

```
# Linux, macOS
MID_DIR=/path/to/restricted python analysis/pkg1_stratified.py

# Windows
set MID_DIR=C:\path\to\restricted
python analysis\pkg1_stratified.py
```

`code/INDEX.md` lists every script in one line and marks the ones that need
`MID_DIR`. Read it first.

Entry points:

- `code/pipeline/main_extended.py` runs the cross-validation and the ensemble
  weight optimization (`--experiment ensemble`, the default) and the
  sensitivity sweeps behind the heatmaps (`--experiment combined`).
- `code/analysis/` holds the analyses added during revision: stratified and
  spatial validation, linear-scale metrics, residuals, the noise-floor
  estimate, the opportunity-model benchmark and the error bounds.
- `code/figures/` regenerates the figures of the article.

Reported numerical results are in `results/`, so the tables of the article can
be checked without re-running anything.

## Repository layout

```
data/      model inputs, the reconstructed matrix and its data dictionary
code/      paths.py, models, pipeline, analysis and figure scripts
results/   numerical results reported in the article
```

## License

Code is released under the MIT license (`LICENSE`). The dataset in `data/` is
released under CC BY 4.0 (`LICENSE-data`). The two differ because a Creative
Commons license is not suited to software.

## Citation

Please cite the article:

Kirste, A., Müller-Ibold, J., and Stumpf, E. (2026). From Survey Sparsity to
Complete Origin-Destination Matrices: Combining Gravity Models and Machine
Learning for German Intercity Travel Demand. *European Transport Research
Review*.

The volume and the article DOI are recorded in the metadata of the archived
record at [10.5281/zenodo.23914867](https://doi.org/10.5281/zenodo.23914867).
Citation metadata for this repository are provided in `CITATION.cff`.

The underlying survey should be cited as requested by the data provider:
infas, DLR, IVT and infas 360 (2025). *Mobilität in Deutschland 2023*
(commissioned by BMV) [data set]. Provided by the BASt MobilityData Campus.

## Contact

Correspondence to the first author:

Ansgar Kirste, ORCID [0000-0003-0638-6840](https://orcid.org/0000-0003-0638-6840)

At the time of this deposit: Institute of Aerospace Systems (ILR), RWTH Aachen
University, kirste@ilr.rwth-aachen.de. Should this address no longer be
reachable, the ORCID record gives the current affiliation.
