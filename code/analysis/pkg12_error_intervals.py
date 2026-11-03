"""
PACKAGE 12 - Replace the R2-based reliability index with an error-size index.

Every cell gets a multiplicative error factor and a 68% interval:
    interval_low  = demand / expected_error_factor
    interval_high = demand * expected_error_factor

The factor means DIFFERENT things per class, so the class is carried explicitly
in `error_basis`:

  imputed   model error.  factor = exp(RMSE_log of the cell's gravity stratum),
            Ensemble, from pkg8_stratified_error_measures.csv.

  reverse   model error under a known reverse flow. The published matrix
            predicts these cells with the reverse flow available (mask_prob=0.0)
            while the cross-validation masked 93% of them, so the generic
            stratum RMSE does not describe them. This script MEASURES the right
            number instead of assuming one: the RNG stream of the 93% dropout is
            replayed exactly (prepare_splits seeds the global RNG, then two
            add_reverse_flow_feature calls per fold - the same order as the
            original loop, with no model fitting), which recovers for every OOF
            row whether it kept its reverse flow. RMSE_log of the ensemble is
            then computed on exactly those rows.

  observed  sampling uncertainty, NOT model error: `demand` is the survey value
            itself. factor = exp(sd_noise_bootstrap) from package 9.
            For mid_count = 1 the nonparametric bootstrap degenerates, so the
            factor is left undefined (NaN) and flagged as not determinable.

Empirical coverage of the 68% intervals is checked on the OOF rows, because
exp(+-RMSE_log) is a 68% interval only if the log residuals are roughly normal.
The measured coverage is reported per stratum rather than assumed.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

EPS = 1e-6
NQ = 5
N_SPLITS, N_REPEATS, SEED = 10, 5, 42
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}


def rmse_log(y, p):
    r = np.log(y + EPS) - np.log(np.maximum(p, EPS))
    return float(np.sqrt(np.mean(r ** 2)))


def coverage(y, p, factor):
    """Share of true values inside [p/factor, p*factor]."""
    lo, hi = p / factor, p * factor
    return float(np.mean((y >= lo) & (y <= hi)))


def main():
    print("=" * 78)
    print("PACKAGE 12 - ERROR-SIZE RELIABILITY INDEX")
    print("=" * 78)

    import data_splitter_extended as splitter
    from main_extended import add_reverse_flow_feature

    # ---------------- replay the dropout RNG stream, no model fitting -------
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=SEED)
    train_full = full[full.mid_count > 0].reset_index(drop=True)
    splits = splitter.generate_repeated_kfold_splits(
        train_full, n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)

    rev_flag, keys = [], []
    for tr, va in splits:
        ft = train_full.iloc[tr].reset_index(drop=True)
        fv = train_full.iloc[va].reset_index(drop=True)
        add_reverse_flow_feature(ft, ft, mask_prob=0.93)          # RNG draw 1
        fve = add_reverse_flow_feature(fv, ft, mask_prob=0.93)    # RNG draw 2
        rev_flag.extend((fve['reverse_flow'].values > 0))
        keys.extend(zip(fve['origin_city'], fve['destination_city']))

    oof = pd.read_csv(RESULTS / 'oof_predictions.csv')
    assert len(oof) == len(rev_flag), f"{len(oof)} vs {len(rev_flag)}"
    aligned = list(zip(oof.origin_city, oof.destination_city)) == keys
    print(f"RNG replay aligned with oof_predictions.csv: {aligned}")
    if not aligned:
        sys.exit("replay misaligned - refusing to continue")
    oof['reverse_known'] = rev_flag
    oof['Pred_Ensemble'] = sum(oof[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    oof['pop_product'] = oof.population_i * oof.population_j

    y, p = oof.True_Flow.values, oof.Pred_Ensemble.values
    sub = oof.reverse_known.values
    rmse_rev = rmse_log(y[sub], p[sub])
    rmse_norev = rmse_log(y[~sub], p[~sub])
    print(f"\nOOF rows with reverse flow retained: {int(sub.sum())} "
          f"({sub.mean():.1%}; the 93% dropout implies ~7% of those that have one)")
    print(f"  ensemble RMSE_log, reverse known   = {rmse_rev:.4f}  "
          f"-> factor {np.exp(rmse_rev):.3f}")
    print(f"  ensemble RMSE_log, reverse unknown = {rmse_norev:.4f}  "
          f"-> factor {np.exp(rmse_norev):.3f}")

    # ---------------- stratum RMSE for imputed cells ------------------------
    pkg8 = pd.read_csv(RESULTS / 'pkg8_stratified_error_measures.csv')
    ens = pkg8[(pkg8.model == 'Ensemble') & (pkg8.feature == 'gravity')
               & (pkg8.scheme == 'quintile')]
    rmse_by_q = dict(zip(ens.bin.astype(int), ens.RMSE_log))

    full = full.copy()
    full['pop_product'] = full.population_origin * full.population_dest
    full['gravity'] = full.pop_product / full.distance_km
    edges = np.quantile(full.gravity.values, np.linspace(0, 1, NQ + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    oof['gravity_quintile'] = pd.cut(oof.gravity, bins=edges,
                                     labels=range(1, NQ + 1),
                                     include_lowest=True).astype(int)

    print(f"\n{'=' * 78}\nEMPIRICAL COVERAGE OF THE 68% INTERVAL (OOF rows)\n{'=' * 78}")
    print(f"{'stratum':26s} {'n':>6s} {'RMSE_log':>9s} {'factor':>8s} "
          f"{'coverage':>9s}")
    cov_rows = []
    for q in range(1, NQ + 1):
        s = oof[oof.gravity_quintile == q]
        f = float(np.exp(rmse_by_q[q]))
        c = coverage(s.True_Flow.values, s.Pred_Ensemble.values, f)
        cov_rows.append({'stratum': f'gravity_Q{q}', 'n': len(s),
                         'rmse_log': rmse_by_q[q], 'factor': f, 'coverage': c})
        print(f"{'imputed, gravity Q' + str(q):26s} {len(s):6d} "
              f"{rmse_by_q[q]:9.4f} {f:8.3f} {c:9.1%}")
    f_rev = float(np.exp(rmse_rev))
    c_rev = coverage(y[sub], p[sub], f_rev)
    cov_rows.append({'stratum': 'reverse_known', 'n': int(sub.sum()),
                     'rmse_log': rmse_rev, 'factor': f_rev, 'coverage': c_rev})
    print(f"{'reverse (reverse known)':26s} {int(sub.sum()):6d} "
          f"{rmse_rev:9.4f} {f_rev:8.3f} {c_rev:9.1%}")
    print(f"\n  nominal coverage of a +-1 sd interval under normality: 68.3%")

    # ---------------- assemble the public matrix ----------------------------
    pub = pd.read_csv(RESULTS / 'od_matrix_80x80.csv')
    noise = pd.read_csv(RESULTS / 'pkg9_noise_per_cell.csv')
    nmap = dict(zip(zip(noise.origin_city, noise.destination_city),
                    zip(noise.sd_noise_bootstrap, noise.bootstrap_degenerate)))

    factors, basis = [], []
    for src, q, o, d in zip(pub.source, pub.gravity_quintile,
                            pub.origin_city, pub.destination_city):
        if src == 'observed':
            sd, degen = nmap.get((o, d), (np.nan, True))
            if degen or not np.isfinite(sd):
                factors.append(np.nan)
                basis.append('not_determinable_single_trip')
            else:
                factors.append(float(np.exp(sd)))
                basis.append('survey_sampling_bootstrap')
        elif src == 'reverse':
            factors.append(f_rev)
            basis.append('model_error_reverse_known')
        else:
            factors.append(float(np.exp(rmse_by_q[int(q)])))
            basis.append('model_error_gravity_stratum')

    pub['expected_error_factor'] = factors
    pub['error_basis'] = basis
    pub['interval_low'] = pub.demand / pub.expected_error_factor
    pub['interval_high'] = pub.demand * pub.expected_error_factor

    cols = ['origin_city', 'destination_city', 'distance_km', 'source',
            'gravity_quintile', 'demand', 'expected_error_factor',
            'error_basis', 'interval_low', 'interval_high', 'mid_count_class']
    pub = pub[cols]
    assert 'reliability' not in pub.columns
    pub.to_csv(RESULTS / 'od_matrix_80x80.csv', index=False)

    # ---------------- summary ------------------------------------------------
    print(f"\n{'=' * 78}\nCLASS SHARES AND ERROR FACTORS\n{'=' * 78}")
    print(f"{'source':10s} {'Q':>2s} {'basis':30s} {'n':>6s} {'share':>7s} "
          f"{'factor median':>13s} {'[p10':>7s} {'p90]':>7s} {'med demand':>11s}")
    rows = []
    grp = pub.groupby(['source', 'error_basis', 'gravity_quintile'], dropna=False)
    for (src, bas, q), g in grp:
        f_all = g.expected_error_factor.dropna()
        fac = float(f_all.median()) if len(f_all) else np.nan
        f10 = float(f_all.quantile(0.10)) if len(f_all) else np.nan
        f90 = float(f_all.quantile(0.90)) if len(f_all) else np.nan
        rec = {'source': src, 'error_basis': bas, 'gravity_quintile': int(q),
               'n': len(g), 'share': len(g) / len(pub),
               'expected_error_factor_median': fac,
               'expected_error_factor_p10': f10,
               'expected_error_factor_p90': f90,
               'per_cell_factor': bas == 'survey_sampling_bootstrap',
               'median_demand': float(g.demand.median()),
               'median_interval_low': float(g.interval_low.median()),
               'median_interval_high': float(g.interval_high.median())}
        rows.append(rec)
        fs = f"{fac:13.3f}" if np.isfinite(fac) else f"{'n/a':>13s}"
        f10s = f"{f10:7.3f}" if np.isfinite(f10) else f"{'-':>7s}"
        f90s = f"{f90:7.3f}" if np.isfinite(f90) else f"{'-':>7s}"
        print(f"{src:10s} {int(q):2d} {bas:30s} {len(g):6d} "
              f"{len(g) / len(pub):7.1%} {fs} {f10s} {f90s} "
              f"{g.demand.median():11.1f}")

    obs_f = pub.loc[pub.error_basis == 'survey_sampling_bootstrap',
                    'expected_error_factor']
    print(f"\nobserved cells with a bootstrap factor (n={len(obs_f)}): "
          f"median {obs_f.median():.3f} | p10 {obs_f.quantile(.10):.3f} | "
          f"p90 {obs_f.quantile(.90):.3f} | max {obs_f.max():.3f}")
    print(f"  of these, factor < 1.01 (weights inside the cell near identical): "
          f"{int((obs_f < 1.01).sum())} ({(obs_f < 1.01).mean():.1%})")

    summary = pd.DataFrame(rows)
    cov = pd.DataFrame([{'source': 'COVERAGE_CHECK', 'error_basis': r['stratum'],
                         'gravity_quintile': -1, 'n': r['n'],
                         'expected_error_factor_median': r['factor'],
                         'rmse_log': r['rmse_log'],
                         'measured_coverage': r['coverage']} for r in cov_rows])
    summary = pd.concat([summary, cov], ignore_index=True)
    summary.to_csv(RESULTS / 'pkg12_reliability_summary.csv', index=False)

    nd = int(pub.expected_error_factor.isna().sum())
    print(f"\ncells without a determinable factor (observed, mid_count = 1): "
          f"{nd} ({nd / len(pub):.1%})")
    print(f"factor range over imputed cells: "
          f"{min(np.exp(v) for v in rmse_by_q.values()):.3f} .. "
          f"{max(np.exp(v) for v in rmse_by_q.values()):.3f}")
    print(f"\nWrote -> od_matrix_80x80.csv, pkg12_reliability_summary.csv")

    write_dictionary(pub, summary, rmse_by_q, f_rev, rmse_rev, cov_rows, nd)
    print(f"Wrote -> data_dictionary.md")


def write_dictionary(pub, summary, rmse_by_q, f_rev, rmse_rev, cov_rows, nd):
    q_rows = '\n'.join(
        f"| `imputed` | {q} | {np.exp(r):.3f} | {r:.4f} | "
        f"{int(((pub.source == 'imputed') & (pub.gravity_quintile == q)).sum())} |"
        for q, r in sorted(rmse_by_q.items()))
    cov_tbl = '\n'.join(
        f"| {r['stratum']} | {r['n']} | {r['factor']:.3f} | {r['coverage']:.1%} |"
        for r in cov_rows)
    n_obs = int((pub.source == 'observed').sum())
    n_rev = int((pub.source == 'reverse').sum())
    n_imp = int((pub.source == 'imputed').sum())

    dd = f"""# Data dictionary - `od_matrix_80x80.csv`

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
| `not_determinable_single_trip` | `observed` | The cell rests on a **single** survey trip. A nonparametric bootstrap over one record has zero spread by construction, so no factor is given. The true uncertainty of these cells is substantial but is not estimable from the data alone. {nd} cells ({nd / len(pub):.1%}). |
| `model_error_reverse_known` | `reverse` | **Model error with the opposite direction observed.** Measured on the cross-validation rows that retained their reverse flow: RMSE_log = {rmse_rev:.4f}, factor {f_rev:.3f}. |
| `model_error_gravity_stratum` | `imputed` | **Model error.** `exp(RMSE_log)` of the ensemble in the cell's gravity quintile. |

## Factors by class

| `source` | gravity quintile | factor | RMSE_log | n |
|---|---|---|---|---|
| `observed` | - | per cell, bootstrap | - | {n_obs} |
| `reverse` | - | {f_rev:.3f} | {rmse_rev:.4f} | {n_rev} |
{q_rows}

Total imputed: {n_imp}.

## Measured interval coverage

`exp(+-RMSE_log)` is a 68% interval only if the log residuals are approximately
normal. That was not assumed but checked against the cross-validation rows:

| stratum | n | factor | measured coverage |
|---|---|---|---|
{cov_tbl}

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
"""
    (RESULTS / 'data_dictionary.md').write_text(dd, encoding='utf-8')


if __name__ == '__main__':
    main()
