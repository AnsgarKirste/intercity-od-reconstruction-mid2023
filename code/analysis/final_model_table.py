"""
Final comparison table over all seven models on the shared 50 OOF folds.

Log-R2 is computed per fold with the pipeline's own definition
(EPS = 1e-6, predictions clipped at EPS) and then averaged over folds;
the standard deviation is the spread across those 50 folds.
The pooled value (one Log-R2 over all 8245 OOF rows at once) is reported
alongside because that is the number main_extended.py prints.
SSI (Liu & Yan Eq. 10) is given for every model so the opportunity-class
baselines stay comparable to the literature.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

import opportunity_models as om

SEVEN = [
    ('Gravity_extended', 'Pred_Gravity_extended'),
    ('Gravity Interaction', 'Pred_Gravity Interaction'),
    ('XGBoost', 'Pred_XGBoost'),
    ('Random Forest', 'Pred_Random Forest'),
    ('Gaussian Process', 'Pred_Gaussian Process'),
    ('Universal Opportunity (global scaling)', 'Pred_UO'),
    ('Radiation', 'Pred_Radiation'),
]

SUPPLEMENTARY = [
    ('UO (per-origin scaling, article)', 'Pred_UO_perorigin'),
    ('UO (alpha=beta=0.5, Liu&Yan prior)', 'Pred_UO_fixed05'),
    ('UO (alpha=beta=0.5, per-origin)', 'Pred_UO_fixed05_perorigin'),
    ('Radiation (per-origin scaling)', 'Pred_Radiation_perorigin'),
]


def summarise(df, col):
    per_fold_r2, per_fold_ssi = [], []
    for _, g in df.groupby('split_index'):
        y, p = g['True_Flow'].values, g[col].values
        per_fold_r2.append(om.calc_log_r2(y, p))
        per_fold_ssi.append(om.calc_ssi(y, p))
    r2 = np.array(per_fold_r2)
    ssi = np.array(per_fold_ssi)
    return {
        'log_r2_mean': r2.mean(), 'log_r2_std': r2.std(ddof=1),
        'log_r2_min': r2.min(), 'log_r2_max': r2.max(),
        'log_r2_pooled': om.calc_log_r2(df['True_Flow'].values, df[col].values),
        'ssi_mean': ssi.mean(), 'ssi_std': ssi.std(ddof=1),
    }


def render(df, items, title):
    print("\n" + "=" * 94)
    print(title)
    print("=" * 94)
    print(f"{'Model':36s} {'Log-R2 mean':>12s} {'sd':>8s} {'[min':>8s} {'max]':>8s} "
          f"{'pooled':>9s} {'SSI':>8s}")
    print("-" * 94)
    rows = []
    for name, col in items:
        if col not in df.columns:
            print(f"{name:36s}  <missing column {col}>")
            continue
        s = summarise(df, col)
        rows.append({'model': name, **s})
        print(f"{name:36s} {s['log_r2_mean']:12.4f} {s['log_r2_std']:8.4f} "
              f"{s['log_r2_min']:8.4f} {s['log_r2_max']:8.4f} "
              f"{s['log_r2_pooled']:9.4f} {s['ssi_mean']:8.4f}")
    return rows


def main():
    path = RESULTS / 'oof_predictions.csv'
    if not path.exists():
        sys.exit(f"missing {path}")
    df = pd.read_csv(path)
    n_folds = df['split_index'].nunique()
    print(f"OOF rows: {len(df)} | folds: {n_folds} | columns: {df.shape[1]}")

    rows = render(df, SEVEN,
                  "FINAL COMPARISON - ALL SEVEN MODELS (50 folds, 5x repeated 10-fold, seed 42)")

    # the optimised ensemble, for context only
    weights = {'Pred_Gravity_extended': 0.09927255396892413,
               'Pred_Gravity Interaction': 0.13944294714964717,
               'Pred_XGBoost': 0.5736150712188206,
               'Pred_Random Forest': 0.15875461252148412,
               'Pred_Gaussian Process': 0.028914815141124}
    df = df.copy()
    df['Pred_Ensemble'] = sum(df[c] * w for c, w in weights.items())
    print("-" * 94)
    s = summarise(df, 'Pred_Ensemble')
    print(f"{'(Ensemble, optimised weights)':36s} {s['log_r2_mean']:12.4f} "
          f"{s['log_r2_std']:8.4f} {s['log_r2_min']:8.4f} {s['log_r2_max']:8.4f} "
          f"{s['log_r2_pooled']:9.4f} {s['ssi_mean']:8.4f}")

    sup = render(df, SUPPLEMENTARY,
                 "SUPPLEMENTARY - OPPORTUNITY MODEL SCALING AND PARAMETER VARIANTS")

    folds = pd.read_csv(RESULTS / 'opportunity_model_folds.csv')
    print(f"\nUO parameters fitted per training fold: "
          f"alpha = {folds.alpha.mean():.3f} +/- {folds.alpha.std(ddof=1):.3f}, "
          f"beta = {folds.beta.mean():.3f} +/- {folds.beta.std(ddof=1):.3f}, "
          f"alpha+beta = {(folds.alpha + folds.beta).mean():.3f}")

    out = pd.DataFrame(rows + sup)
    out.to_csv(RESULTS / 'final_model_comparison.csv', index=False)
    print(f"\nWrote -> {RESULTS / 'final_model_comparison.csv'}")


if __name__ == '__main__':
    main()
