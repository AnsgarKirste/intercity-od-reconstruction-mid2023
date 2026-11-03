"""
TASK 3 - Driver: produce OOF predictions of the Universal Opportunity model and
the classical Radiation model on the SAME 50 folds as the ensemble experiment,
and append them to results/oof_predictions.csv.

Evaluation protocol, identical to the other five models:
  - folds      : splitter.generate_repeated_kfold_splits(..., n_splits=10,
                 n_repeats=5, random_state=42) on the observed pairs
  - target     : weighted_sum
  - metric     : calc_log_r2 (EPS = 1e-6, predictions clipped at EPS)
  - features   : ONLY population and distance. No reverse flow, no tourism,
                 no transport-quality features.

Variants produced (see opportunity_models.py for the formulae):
  Pred_UO                      Eq. (4), (alpha,beta) fitted per training fold,
                               global scaling
  Pred_Radiation               Eq. (8), parameter free, global scaling
  Pred_UO_perorigin            as Pred_UO but per-origin scaling C_i  [reported in the article]
  Pred_Radiation_perorigin     as Pred_Radiation but per-origin scaling C_i
  Pred_UO_fixed05              Eq. (4) with alpha=beta=0.5 (the intercity regime
                               reported in Fig. 2o of Liu & Yan), global scaling
  Pred_UO_fixed05_perorigin    as above with per-origin scaling

Scaling: a per-origin C_i is estimated from the observed outflows of that city
and therefore inherits the survey selection the imputation is meant to repair,
whereas a global C treats all origins alike. Both are produced. The article
reports the per-origin (production-constrained) variant as the headline value,
because it is the formally correct form and the more favourable one for the UO
model, and gives the global variant alongside; the ensemble analyses in pkg1,
pkg2, pkg3 and pkg8 use the global column Pred_UO.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, RESULTS, MID_DIR, add_modules_to_path, require_mid
add_modules_to_path()


import numpy as np
import pandas as pd

import data_splitter_extended as splitter

import opportunity_models as om

N_SPLITS, N_REPEATS, RANDOM_STATE = 10, 5, 42
GRID_STEP = 0.05


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("TASK 3 - UNIVERSAL OPPORTUNITY + RADIATION BASELINES")
    print("=" * 78)
    print(__doc__.split('Scaling rationale')[0].split('Variants produced')[0].strip())
    print()

    # ---------------------------------------------------------------- data --
    city_features = pd.read_csv(DATA / 'city_features.csv')
    require_mid('od_pairs.csv')
    od_pairs = pd.read_csv(MID_DIR / 'od_pairs.csv')
    cities, pop, dist, idx = om.build_matrices(od_pairs, city_features)
    sij = om.compute_sij(dist, pop)
    print(f"Cities: {len(cities)} | s_ij range: {sij.min():.0f} .. {sij.max():.0f} "
          f"| total population: {pop.sum():.0f}")

    # ------------------------------------------- consistency check UO(0,1) --
    P_uo01 = om.uo_probabilities(pop, sij, 0.0, 1.0)
    P_rad = om.radiation_probabilities(pop, sij)
    max_abs = float(np.max(np.abs(P_uo01 - P_rad)))
    rel = max_abs / float(np.max(P_rad))
    passed = max_abs < 1e-12
    print("\nCONSISTENCY CHECK  UO(alpha=0, beta=1)  ==  Radiation model, Eq. (8)")
    print(f"  max |P_UO(0,1) - P_radiation| = {max_abs:.3e}   "
          f"(relative to max P = {rel:.3e})")
    print(f"  RESULT: {'PASS - identical to machine precision' if passed else 'FAIL'}")
    if not passed:
        sys.exit("UO(0,1) does not reproduce the radiation model - aborting")

    # --------------------------------------------------------------- folds --
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=RANDOM_STATE)
    train_df_full = full_df[full_df['mid_count'] > 0].reset_index(drop=True)
    splits = splitter.generate_repeated_kfold_splits(
        train_df_full, n_splits=N_SPLITS, n_repeats=N_REPEATS,
        random_state=RANDOM_STATE)
    print(f"\nFolds: {len(splits)} | observed pairs: {len(train_df_full)}")

    city_i = train_df_full['origin_city'].map(idx).values
    city_j = train_df_full['destination_city'].map(idx).values
    y_all = train_df_full['weighted_sum'].values

    grid = om.simplex_grid(GRID_STEP)
    print(f"Grid: {len(grid)} (alpha,beta) points, step {GRID_STEP}, alpha+beta <= 1")

    # cache the probability matrices once - they do not depend on the fold
    print("Pre-computing probability matrices over the grid...", end=' ', flush=True)
    P_cache = {(a, b): om.uo_probabilities(pop, sij, a, b) for a, b in grid}
    print("done.")
    P_fixed05 = om.uo_probabilities(pop, sij, 0.5, 0.5)

    cols = ['Pred_UO', 'Pred_Radiation', 'Pred_UO_perorigin',
            'Pred_Radiation_perorigin', 'Pred_UO_fixed05',
            'Pred_UO_fixed05_perorigin']
    out = {c: [] for c in cols}
    meta = {k: [] for k in ('split_index', 'origin_city', 'destination_city',
                            'True_Flow', 'alpha', 'beta')}
    fold_rows = []

    for f, (tr, va) in enumerate(splits):
        ti, tj, ty = city_i[tr], city_j[tr], y_all[tr]
        vi, vj, vy = city_i[va], city_j[va], y_all[va]

        # --- fit (alpha, beta) on the TRAINING rows only --------------------
        alpha, beta, _ = om.fit_alpha_beta(
            lambda a, b: P_cache[(a, b)], ti, tj, ty, grid)
        P_uo = P_cache[(alpha, beta)]

        preds = {}
        for name, P in (('UO', P_uo), ('Radiation', P_rad), ('UO_fixed05', P_fixed05)):
            c_g = om.estimate_scaling(P, ti, tj, ty)
            c_o = om.estimate_scaling(P, ti, tj, ty, per_origin=True,
                                      n_cities=len(cities))
            preds[name] = om.predict(P, vi, vj, c_g)
            preds[name + '_perorigin'] = om.predict(P, vi, vj, c_o)

        out['Pred_UO'].extend(preds['UO'])
        out['Pred_Radiation'].extend(preds['Radiation'])
        out['Pred_UO_perorigin'].extend(preds['UO_perorigin'])
        out['Pred_Radiation_perorigin'].extend(preds['Radiation_perorigin'])
        out['Pred_UO_fixed05'].extend(preds['UO_fixed05'])
        out['Pred_UO_fixed05_perorigin'].extend(preds['UO_fixed05_perorigin'])

        n_val = len(va)
        meta['split_index'].extend([f + 1] * n_val)
        meta['origin_city'].extend(train_df_full['origin_city'].values[va])
        meta['destination_city'].extend(train_df_full['destination_city'].values[va])
        meta['True_Flow'].extend(vy)
        meta['alpha'].extend([alpha] * n_val)
        meta['beta'].extend([beta] * n_val)

        rec = {'split_index': f + 1, 'alpha': alpha, 'beta': beta}
        for k, v in preds.items():
            rec[f'log_r2_{k}'] = om.calc_log_r2(vy, v)
            rec[f'ssi_{k}'] = om.calc_ssi(vy, v)
        fold_rows.append(rec)
        print(f"  Fold {f + 1}/{len(splits)}  alpha={alpha:.2f} beta={beta:.2f}  "
              f"UO Log-R2={rec['log_r2_UO']:.4f}  RM Log-R2={rec['log_r2_Radiation']:.4f}",
              end='\r')

    print("\n  Done.")
    new_df = pd.DataFrame({**meta, **out})

    # ------------------------------------------------- merge into the CSV --
    oof_path = RESULTS / 'oof_predictions.csv'
    oof = pd.read_csv(oof_path)
    if len(oof) != len(new_df):
        sys.exit(f"row count mismatch: {len(oof)} vs {len(new_df)}")

    key_old = list(zip(oof['split_index'], oof['origin_city'], oof['destination_city']))
    key_new = list(zip(new_df['split_index'], new_df['origin_city'],
                       new_df['destination_city']))
    aligned = key_old == key_new
    tf_match = bool(np.allclose(oof['True_Flow'].values, new_df['True_Flow'].values))
    print(f"\nFold alignment with existing OOF file: "
          f"{'IDENTICAL' if aligned else 'MISMATCH'} | True_Flow equal: {tf_match}")
    if not (aligned and tf_match):
        sys.exit("fold alignment failed - refusing to write")

    for c in cols:
        oof[c] = new_df[c].values
    oof['uo_alpha'] = new_df['alpha'].values
    oof['uo_beta'] = new_df['beta'].values
    oof.to_csv(oof_path, index=False)
    print(f"Appended {len(cols) + 2} columns -> {oof_path}  ({oof.shape[1]} cols total)")

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RESULTS / 'opportunity_model_folds.csv', index=False)
    print(f"Wrote per-fold detail -> {RESULTS / 'opportunity_model_folds.csv'}")

    # ------------------------------------------------------------ summary --
    print("\n" + "=" * 78)
    print("FITTED PARAMETERS ACROSS THE 50 FOLDS")
    print("=" * 78)
    print(f"  alpha: mean {folds.alpha.mean():.3f}  median {folds.alpha.median():.3f}  "
          f"min {folds.alpha.min():.2f}  max {folds.alpha.max():.2f}")
    print(f"  beta : mean {folds.beta.mean():.3f}  median {folds.beta.median():.3f}  "
          f"min {folds.beta.min():.2f}  max {folds.beta.max():.2f}")
    print(f"  alpha+beta: mean {(folds.alpha + folds.beta).mean():.3f}")
    print("  most frequent (alpha,beta): "
          f"{folds.groupby(['alpha', 'beta']).size().idxmax()} "
          f"({folds.groupby(['alpha', 'beta']).size().max()}/50 folds)")

    print("\n" + "=" * 78)
    print("OPPORTUNITY MODEL VARIANTS (mean +/- sd over the 50 folds)")
    print("=" * 78)
    print(f"{'variant':30s} {'Log-R2 mean':>12s} {'sd':>8s} {'SSI mean':>10s} {'sd':>8s}")
    print("-" * 72)
    for k in ['UO', 'UO_perorigin', 'Radiation', 'Radiation_perorigin',
              'UO_fixed05', 'UO_fixed05_perorigin']:
        print(f"{k:30s} {folds[f'log_r2_{k}'].mean():12.4f} "
              f"{folds[f'log_r2_{k}'].std(ddof=1):8.4f} "
              f"{folds[f'ssi_{k}'].mean():10.4f} "
              f"{folds[f'ssi_{k}'].std(ddof=1):8.4f}")

    print(f"\nRuntime: {(time.time() - t0) / 60:.2f} min")


if __name__ == '__main__':
    main()
