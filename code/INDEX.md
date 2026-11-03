# Code index

One line per file. Grouped by role.

> **Note on paths.** All scripts resolve their inputs through `paths.py`, which
> defines `DATA`, `RESULTS` and `FIGURES` relative to the repository, and
> `MID_DIR` for the restricted survey derivatives. Entries marked **MiD** below
> need `MID_DIR` to be set; all others run on the repository alone.

## `paths.py`

The single place where directory locations are defined. Importing it also puts
`models/` and `pipeline/` on the module search path, because those modules
import each other by plain module name.

## `models/` — one module per model, each exposing `fit` / `predict` / `evaluate`

| File | What it does |
|---|---|
| `gravity_model_basic.py` | Classic gravity model on population and distance only, fitted by OLS in log space. |
| `gravity_model_extended.py` | Gravity model extended by tourism and transport-quality features, fitted by weighted least squares. |
| `gravity_model_interactions.py` | Extended gravity model plus six multiplicative interaction terms (populations, distance, quality matching). |
| `gravity_utils.py` | Shared helpers: log-R², the metric bundle, sample weights derived from `mid_count`, and the global `EPSILON`. |
| `random_forest_model.py` | Random Forest regressor on the log-transformed flow, with optional `mid_count` sample weighting. |
| `xgboost_model.py` | XGBoost regressor on the log-transformed flow, with optional `mid_count` sample weighting. |
| `poisson_regression_model.py` | Poisson regression baseline on the raw counts. |
| `gaussian_process_model.py` | Gaussian Process regression (Matérn + white noise) on standardized features. |
| `opportunity_models.py` | Universal Opportunity model (Liu & Yan 2020, Eq. 4/5) and the classical radiation model, plus `s_ij`, the Sørensen index and the probability-to-flow scaling. |

## `pipeline/` — data preparation and the experiment orchestrator

| File | What it does |
|---|---|
| `prepare_feature_data.py` **MiD** | Builds `city_features.csv` and `od_pairs.csv` from the raw MiD trip records and the city list (`german_cities_100k_fix.xlsx`, both in `MID_DIR`) using the city code mapping table. Writes to `MID_DIR`, since `od_pairs.csv` is restricted. |
| `data_splitter_extended.py` **MiD** | Loads and merges city features onto OD pairs, produces train/validation splits and the repeated K-fold split indices. |
| `main_extended.py` **MiD** | Experiment orchestrator, `--experiment {ensemble,combined,train_size,data_availability,correlation,reverse_flow,reverse_predict,reverse_ensemble}`. The default `ensemble` is the cross-validation and weight optimization behind the published matrix; `combined` is the sensitivity sweep behind the heatmaps. |
| `results_visualizer.py` | Writes `detailed_results.csv` and the sensitivity figures (Figure 4) from the records of the sweep experiments. Called by `main_extended.py`. |

## `analysis/` — the revision analyses

| File | What it does |
|---|---|
| `export_oof_predictions.py` **MiD** | Replays the ensemble cross-validation and writes every out-of-fold prediction with its city pair and fold identifiers (no record counts). Basis for all downstream analyses. |
| `ablation_gravity_components.py` | Re-optimizes the ensemble weights with the gravity models removed, on the stored OOF matrix and without retraining. |
| `run_opportunity_oof.py` **MiD** | Produces Universal Opportunity and radiation OOF predictions on the same 50 folds as the other models. |
| `final_model_table.py` | Seven-model comparison table: fold mean and standard deviation of Log-R², plus the Sørensen index. |
| `weight_stability.py` | Measures how flat the ensemble objective is along the XGBoost ↔ Random Forest trade-off. |
| `repro_pinned.py` **MiD** | Re-runs the ensemble cross-validation in the pinned library environment and compares against the published numbers. |
| `pkg1_stratified.py` **MiD** | Stratified Log-R² by gravity, distance and population product, plus the observed-versus-unobserved distribution comparison with overlap coefficients. |
| `pkg2_linear_metrics.py` | Linear-space R², MAE, RMSE and CPC, overall and by flow-volume quintile. |
| `pkg3_residuals.py` | Log-space residuals against four covariates, binned means, and the residual overview figure. |
| `pkg4_plausibility.py` **MiD** | Spearman rank correlation of the reconstructed demand against car and rail travel time, separately for observed and imputed pairs. |
| `spatial_holdout.py` **MiD** | City-level holdout (random and geographic partitions) instead of random pair-wise folds. |
| `pkg7_public_dataset.py` **MiD** | Builds the public 6320-pair matrix and classifies each cell as observed, reverse-inferred or imputed. |
| `pkg8_stratified_errors.py` **MiD** | RMSE, MAE, bias and R² per stratum for every model, to separate genuine error from low target variance. |
| `pkg9_noise_floor.py` **MiD** | Bootstraps the survey sampling noise per cell from the raw trip records. Requires the MiD trip records themselves, which are not redistributed here. |
| `pkg10_reliability_index.py` **MiD** | Regime-dependent R²-based reliability index. **Superseded by `pkg12_error_intervals.py`.** |
| `pkg12_error_intervals.py` **MiD** | Error-factor reliability index and 68 % intervals; produces the `reliability`-free version of the published matrix. |

## `figures/`

| File | What it does |
|---|---|
| `visualize_network_connectivity.py` | Draws the connectivity map of Figure 1. Unchanged original; `pkg11_fix_saarbruecken.py` patches its city-code lookup at import time rather than editing it. |
| `render_heatmaps_etrr.py` | Renders the per-model R² heatmaps and defines the figure style (serif, font sizes, 300 dpi) used by the newer figure scripts. |
| `pkg6b_bias_scatter.py` | Two-panel scatter of daily volume against distance and population product, observed versus imputed, shared color scale. |
| `pkg11_fix_saarbruecken.py` | Fixes the city-code mismatch that silently dropped Saarbrücken from Figure 1, using the project's own mapping table. Imported as a dependency by `pkg15_fig1_final.py`. Both Figure 1 scripts download the Natural Earth basemap and therefore need network access. |
| `pkg15_fig1_final.py` | Final Figure 1, both panels, with the legend inside the map and a common crop. |

## `../data/` — inputs and the published matrix

| File | Contents |
|---|---|
| `od_matrix_80x80.csv` | The published matrix, 6320 directed pairs. Archived output of the dataset chain described at the end of this file. |
| `data_dictionary.md` | Columns, units and the meaning of the error factors. |
| `city_features.csv` | The 80 cities with coordinates and population (official statistics) and the tourism, transport-quality and residential-quality indicators, which are expansion-weighted means over the MiD trip records of each city (see `prepare_feature_data.py`). No record counts. |
| `sparse_OD_Matrix_80x80.csv` | The observed flows in matrix form, keyed by municipality code. Input of the Figure 1 scripts. |
| `car_travel_time_matrix_hours.csv`, `train_travel_time_matrix_hours.csv` | Ground travel times between the 80 cities, used as accessibility proxies in the plausibility check. |
| `city_code_mapping.txt` | Translation between the municipality codes used by the survey and by the feature table. |

## `../results/` — what each output file is, and which script writes it

| File | Written by | Contents |
|---|---|---|
| `detailed_results.csv` | `main_extended.py --experiment combined` **MiD** | Per-run record of the training-size sweep: R², RMSE and sample counts for every model, training share and seed. Input of `render_heatmaps_etrr.py`. |
| `final_imputed_matrix.csv` | `main_extended.py` **MiD** | Predicted flow for every city pair from the final ensemble fit, before the provenance and error-factor columns are added. Input of `pkg4_plausibility.py` and `pkg7_public_dataset.py`. |
| `oof_predictions.csv` | `export_oof_predictions.py`, extended by `run_opportunity_oof.py` | Every out-of-fold prediction of all seven models, one row per (fold, city pair), with the pair identifiers, fold and repeat index, target value and the covariates (distance, populations, gravity). No record counts. The basis for every downstream analysis in `analysis/`. 8245 rows. |
| `spatial_holdout_predictions.csv` | `spatial_holdout.py` **MiD** | Per-row predictions of the city-level holdout, for both the random and the geographic partition. |
| `repro_pinned.log` | `repro_pinned.py` **MiD** | Console record of the pinned-environment reproduction, including the library version block and the comparison against the published ensemble weights. |
| `spatial_holdout.log` | `spatial_holdout.py` **MiD** | Console record of the city-level holdout, including per-group sizes and the reverse-flow availability check. |
| `ablation_gravity_components.csv` | `ablation_gravity_components.py` | Ensemble weights and Log-R² for the four model subsets. |
| `final_model_comparison.csv` | `final_model_table.py` | Seven-model comparison: fold mean and sd of Log-R², pooled value, Sørensen index. |
| `opportunity_model_folds.csv` | `run_opportunity_oof.py` **MiD** | Per-fold fitted α and β of the Universal Opportunity model, with Log-R² and SSI. |
| `weight_stability_profile.csv` | `weight_stability.py` | Log-R² along the XGBoost ↔ Random Forest weight trade-off. |
| `pkg1_stratified_log_r2.csv` | `pkg1_stratified.py` **MiD** | Log-R² per model and stratum (terciles and quintiles of gravity, distance, population product). |
| `pkg1_distribution_shift.csv` | `pkg1_stratified.py` **MiD** | Quartiles and overlap coefficients, observed versus unobserved pairs. |
| `pkg2_linear_metrics.csv` | `pkg2_linear_metrics.py` | Linear-space R², MAE, RMSE and CPC, overall and by flow quintile. |
| `pkg3_residual_bins.csv` | `pkg3_residuals.py` | Binned mean, sd and median of the log residuals against four covariates. |
| `pkg4_plausibility.csv` | `pkg4_plausibility.py` **MiD** | Spearman correlations of demand against the accessibility proxies. |
| `pkg4_demand_with_accessibility.csv` | `pkg4_plausibility.py` **MiD** | Per-pair demand joined with car, rail and minimum travel time. |
| `pkg8_stratified_error_measures.csv` | `pkg8_stratified_errors.py` **MiD** | RMSE, MAE, bias, R² and target sd per stratum, all models. |
| `pkg9_noise_floor.csv` | `pkg9_noise_floor.py` **MiD** | Per-stratum sampling-noise estimates against the ensemble RMSE. |
| `pkg9_noise_per_cell.csv` | `pkg9_noise_floor.py` **MiD** | Bootstrap sampling-noise estimate (`sd_noise_bootstrap`, degenerate flag) for each observed cell, with its covariates. The record count and the estimators derived from it are not included. |
| `pkg10_reliability_index.csv` | `pkg10_reliability_index.py` **MiD** | Composition of the R²-based reliability index. **Superseded by `pkg12_reliability_summary.csv`.** |
| `pkg12_reliability_summary.csv` | `pkg12_error_intervals.py` **MiD** | Class shares, error factors and the measured interval coverage. |
| `spatial_holdout_groups.csv` | `spatial_holdout.py` **MiD** | Per-group sizes and Log-R² of the city-level holdout. |
| `spatial_holdout_summary.csv` | `spatial_holdout.py` **MiD** | Random versus spatial comparison per model. |

## Scripts that need the restricted survey data

`od_pairs.csv`, which holds the exact number of survey records behind each city
pair, is not redistributed; see README.md. The entries marked **MiD** above read
it through `MID_DIR` and stop with an explicit message when it is absent.
`pkg9_noise_floor.py` and `prepare_feature_data.py` additionally need the MiD
trip records themselves, and the latter the city list
`german_cities_100k_fix.xlsx`.

## Ensemble weight sets

Three weight vectors appear in the code, and the scripts state which one they
use:

| Set | XGBoost / Random Forest / Gravity Int. / Gravity Ext. / GP | Where |
|---|---|---|
| article | 0.4265 / 0.3270 / 0.1421 / 0.0779 / 0.0265 | The values reported in the article (original environment). `repro_pinned.py` compares against them. |
| first replay | 0.5736 / 0.1588 / 0.1394 / 0.0993 / 0.0289 | The run that produced `oof_predictions.csv` under a more recent library set. Used by `final_model_table.py`, `ablation_gravity_components.py` and `weight_stability.py`, which analyse that OOF matrix with its own optimum. |
| pinned | 0.4385 / 0.3129 / 0.1198 / 0.0988 / 0.0301 | The reproduction in the pinned environment (`repro_pinned.log`). Used for the ensemble column of `pkg1`, `pkg2`, `pkg3`, `pkg8` and `pkg12`, and hence for the error factors of the published matrix. |

The individual model scores are identical to four decimals across the three
runs; only the split of weight between XGBoost and Random Forest moves, which
`weight_stability.py` shows to be a flat direction of the objective. This is
discussed in the article.

Everything else runs on this repository alone, which covers the model comparison
tables, the linear-scale metrics, the residual analysis, the weight-stability
profile, the ablation, and Figures 1, 4 and 7.

## The dataset chain

`pkg7_public_dataset.py` builds the matrix and classifies each cell,
`pkg10_reliability_index.py` adds the gravity quintile, and
`pkg12_error_intervals.py` replaces the reliability index by the error factors
and intervals. The three run in that order and write to `results/`;
`data/od_matrix_80x80.csv` and `data/data_dictionary.md` are the archived output
of the last step.
