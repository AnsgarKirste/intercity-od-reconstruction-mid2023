# Data dictionary - `od_matrix_80x80.csv`

Reconstructed intercity origin-destination demand matrix for 80 German cities,
derived from the *Mobilitaet in Deutschland* (MiD) 2023 household travel survey
and a weighted model ensemble.

One row per **directed** city pair. 80 cities x 79 destinations = **6320 rows**.
Intra-city pairs (i = j) are not part of the matrix.

| Column | Type | Unit | Description |
|---|---|---|---|
| `origin_city` | string | - | Name of the origin city. |
| `destination_city` | string | - | Name of the destination city. |
| `distance_km` | float | kilometres | Great-circle distance between the two city centroids. |
| `source` | category | - | Provenance of `demand`: `observed`, `reverse`, `imputed`. |
| `gravity_quintile` | integer 1-5 | - | Stratum of the pair on `gravity = m_i * m_j / d_ij`; quintile edges computed over all 6320 pairs. 1 = lowest gravity. |
| `demand` | float | trips per day | Reconstructed daily travel volume. For `observed` this is the survey-weighted trip count; otherwise the ensemble prediction. |
| `expected_error_factor` | float, >= 1 | multiplicative | Typical multiplicative error of `demand`. Empty where not determinable. |
| `error_basis` | category | - | What the factor measures; see below. Required to read the factor correctly. |
| `interval_low` | float | trips per day | `demand / expected_error_factor`. |
| `interval_high` | float | trips per day | `demand * expected_error_factor`. |
| `mid_count_class` | category | survey records | Binned number of underlying MiD survey records: `0`, `1-4`, `5-9`, `>=10`. |

## The error factor replaces the earlier reliability index

Previous versions of this file carried a `reliability` column holding an
R^2-type score. That column has been **removed**. An R^2 answers "how much of
the variance in this stratum is explained", which is not what a user of a single
cell needs, and it collapses towards zero in strata where the models in fact
have ordinary absolute error. `expected_error_factor` states the error directly:

    interval_low = demand / factor        interval_high = demand * factor

A factor of 3 means the true value is typically within a third to three times
the stated demand.

## `error_basis` - the factor does not mean the same thing everywhere

| `error_basis` | `source` | What the factor measures |
|---|---|---|
| `survey_sampling_bootstrap` | `observed` | **Sampling uncertainty only.** `demand` is the survey value itself, so there is no model error. The factor is `exp(sd)` of a nonparametric bootstrap over the underlying MiD trip records, 1000 draws. |
| `not_determinable_single_trip` | `observed` | The cell rests on a **single** survey trip. A nonparametric bootstrap over one record has zero spread by construction, so no factor is given. The true uncertainty of these cells is substantial but is not estimable from the data alone. 612 cells (9.7%). |
| `model_error_reverse_known` | `reverse` | **Model error with the opposite direction observed.** Measured on the cross-validation rows that retained their reverse flow: RMSE_log = 1.2023, factor 3.328. |
| `model_error_gravity_stratum` | `imputed` | **Model error.** `exp(RMSE_log)` of the ensemble in the cell's gravity quintile. |

## Factors by class

| `source` | gravity quintile | factor | RMSE_log | n |
|---|---|---|---|---|
| `observed` | - | per cell, bootstrap | - | 1649 |
| `reverse` | - | 3.328 | 1.2023 | 315 |
| `imputed` | 1 | 4.902 | 1.5897 | 1188 |
| `imputed` | 2 | 2.844 | 1.0451 | 1134 |
| `imputed` | 3 | 3.146 | 1.1461 | 1000 |
| `imputed` | 4 | 3.428 | 1.2320 | 730 |
| `imputed` | 5 | 3.273 | 1.1856 | 304 |

Total imputed: 4356.

## Measured interval coverage

`exp(+-RMSE_log)` is a 68% interval only if the log residuals are approximately
normal. That was not assumed but checked against the cross-validation rows:

| stratum | n | factor | measured coverage |
|---|---|---|---|
| gravity_Q1 | 250 | 4.902 | 83.2% |
| gravity_Q2 | 475 | 2.844 | 67.2% |
| gravity_Q3 | 970 | 3.146 | 70.4% |
| gravity_Q4 | 2130 | 3.428 | 66.2% |
| gravity_Q5 | 4420 | 3.273 | 73.5% |
| reverse_known | 445 | 3.328 | 70.3% |

Nominal coverage of a +-1 sd interval under normality is 68.3%. Read the
intervals against the measured column, not the nominal one.

## Deliberate omissions

Exact `mid_count` values and `average_weight` are **not** published, so that no
column here reproduces a quantity of the restricted file. `mid_count_class`
retains the information needed to judge data density. The same applies to the
other files of the repository: `results/oof_predictions.csv` and
`results/pkg9_noise_per_cell.csv` carry no record counts either.

One equivalence is unavoidable and is stated here so that it is not read as an
oversight: `error_basis = not_determinable_single_trip` marks exactly the
observed cells that rest on one survey record. For these cells the record count
is therefore known to be 1, and `demand` equals the expansion factor of that
single record. That a substantial share of the observed cells rests on a single
reported trip is stated in the article.

## Units

`demand`, `interval_low` and `interval_high` are in trips per day in the same
weighting as the MiD 2023 survey expansion factors. `distance_km` is in
kilometres. `expected_error_factor` is a dimensionless multiplicative factor
>= 1.
