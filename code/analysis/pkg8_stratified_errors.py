"""
PACKAGE 8 - Variance-independent error measures per stratum, all models.

Rationale: Log-R2 = 1 - SSE/SST falls mechanically in narrow strata because the
target variance SST shrinks there, even when the absolute error is unchanged.
Reporting RMSE_log next to R2_log separates "the model is worse here" from
"there is less variance to explain here".

Per stratum and per model:
  n               number of OOF rows in the stratum
  sd_log_true     sd of log(True_Flow + EPS)   <- the variance available
  RMSE_log        sqrt(mean(r^2)),  r = log(y+EPS) - log(max(yhat,EPS))
  MAE_log         mean(|r|)
  Bias_log        mean(r)            r > 0 = under-prediction
  R2_log          pipeline definition, identical to main_extended

Strata: quintiles of gravity, distance_km and the population product. Bin edges
are taken over ALL 6320 directed pairs (observed and unobserved), identical to
package 1, so the strata are comparable across the two outputs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

EPS = 1e-6
MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost', 'Random Forest',
          'Gaussian Process', 'UO', 'Radiation']
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}
FEATURES = ['gravity', 'distance_km', 'pop_product']
NQ = 5


def measures(y, p):
    log_t = np.log(y + EPS)
    log_p = np.log(np.maximum(p, EPS))
    r = log_t - log_p
    ss_res = np.sum(r ** 2)
    ss_tot = np.sum((log_t - log_t.mean()) ** 2)
    return {
        'sd_log_true': float(log_t.std(ddof=1)),
        'RMSE_log': float(np.sqrt(np.mean(r ** 2))),
        'MAE_log': float(np.mean(np.abs(r))),
        'Bias_log': float(np.mean(r)),
        'R2_log': float(1 - ss_res / ss_tot),
    }


def main():
    import data_splitter_extended as splitter
    _, _, full = splitter.prepare_splits(train_size=1.0, random_state=42)
    full = full.copy()
    full['pop_product'] = full.population_origin * full.population_dest
    full['gravity'] = full.pop_product / full.distance_km

    oof = pd.read_csv(RESULTS / 'oof_predictions.csv')
    oof['pop_product'] = oof.population_i * oof.population_j
    oof['Pred_Ensemble'] = sum(oof[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    names = MODELS + ['Ensemble']

    print("=" * 78)
    print("PACKAGE 8 - STRATIFIED ERROR MEASURES")
    print("=" * 78)

    rows = []
    for f in FEATURES:
        edges = np.quantile(full[f].values, np.linspace(0, 1, NQ + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        full_bin = pd.cut(full[f], bins=edges, labels=range(1, NQ + 1),
                          include_lowest=True)
        oof_bin = pd.cut(oof[f], bins=edges, labels=range(1, NQ + 1),
                         include_lowest=True)

        print(f"\n{'=' * 78}\nQUINTILES OF {f}\n{'=' * 78}")
        for b in range(1, NQ + 1):
            sub_full = full[full_bin == b]
            sub = oof[oof_bin == b]
            n_un = int((sub_full.mid_count == 0).sum())
            n_ob = int((sub_full.mid_count > 0).sum())
            y = sub['True_Flow'].values
            print(f"\n  bin {b}: {sub_full[f].min():.4g}-{sub_full[f].max():.4g} | "
                  f"OOF rows {len(sub)} | unobserved {n_un}/{n_ob + n_un} "
                  f"({n_un / max(n_ob + n_un, 1):.1%}) | "
                  f"sd(log y) = {np.log(y + EPS).std(ddof=1):.4f}")
            print(f"    {'model':22s} {'RMSE_log':>9s} {'MAE_log':>9s} "
                  f"{'Bias_log':>9s} {'R2_log':>9s}")
            for m in names:
                mm = measures(y, sub[f'Pred_{m}'].values)
                rows.append({'feature': f, 'scheme': 'quintile', 'bin': b,
                             'lo': float(sub_full[f].min()),
                             'hi': float(sub_full[f].max()),
                             'model': m, 'n': len(sub),
                             'n_observed_pairs': n_ob, 'n_unobserved_pairs': n_un,
                             'frac_unobserved': n_un / max(n_ob + n_un, 1),
                             **mm})
                print(f"    {m:22s} {mm['RMSE_log']:9.4f} {mm['MAE_log']:9.4f} "
                      f"{mm['Bias_log']:+9.4f} {mm['R2_log']:9.4f}")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'pkg8_stratified_error_measures.csv', index=False)

    print("\n" + "=" * 78)
    print("ENSEMBLE: R2 vs RMSE ACROSS GRAVITY QUINTILES")
    print("=" * 78)
    e = out[(out.model == 'Ensemble') & (out.feature == 'gravity')]
    print(f"{'bin':>4s} {'%unobs':>8s} {'sd_log_true':>12s} {'RMSE_log':>9s} "
          f"{'R2_log':>9s}")
    for _, r in e.iterrows():
        print(f"{int(r['bin']):4d} {r['frac_unobserved']:8.1%} "
              f"{r['sd_log_true']:12.4f} {r['RMSE_log']:9.4f} {r['R2_log']:9.4f}")
    print(f"\nRMSE_log span over the quintiles: "
          f"{e.RMSE_log.min():.4f} .. {e.RMSE_log.max():.4f} "
          f"(ratio {e.RMSE_log.max() / e.RMSE_log.min():.2f}x)")
    print(f"R2_log  span over the quintiles: "
          f"{e.R2_log.min():.4f} .. {e.R2_log.max():.4f}")
    print(f"sd_log_true span:                 "
          f"{e.sd_log_true.min():.4f} .. {e.sd_log_true.max():.4f} "
          f"(ratio {e.sd_log_true.max() / e.sd_log_true.min():.2f}x)")

    print(f"\nWrote -> pkg8_stratified_error_measures.csv")


if __name__ == '__main__':
    main()
