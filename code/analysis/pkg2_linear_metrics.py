"""
PACKAGE 2 - Metrics in LINEAR space.

Reported per model (and for the weighted ensemble), on the 8245 OOF rows:

  R2    = 1 - sum((y - yhat)^2) / sum((y - mean(y))^2)      [linear, not log]
  MAE   = mean(|y - yhat|)
  RMSE  = sqrt(mean((y - yhat)^2))
  CPC   = Common Part of Commuters (Lenormand et al. 2016; also called the
          Soerensen index for flows):

                      2 * sum_ij min(yhat_ij, y_ij)
              CPC =  --------------------------------
                       sum_ij yhat_ij + sum_ij y_ij

          CPC = 1 for a perfect reproduction of every flow, CPC = 0 if the
          predicted and observed flows share no mass. Unlike R2 it is bounded
          in [0,1] and is dominated by the large flows, because it compares
          total mass rather than per-pair deviations.

In addition every metric is reported separately for the quintiles of True_Flow,
so the behaviour on small versus large flows is visible.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost', 'Random Forest',
          'Gaussian Process', 'UO', 'Radiation']
PINNED_W = {'Gravity_extended': 0.0988, 'Gravity Interaction': 0.1198,
            'XGBoost': 0.4385, 'Random Forest': 0.3129, 'Gaussian Process': 0.0301}


def metrics(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        'R2_linear': 1 - ss_res / ss_tot,
        'MAE': float(np.mean(np.abs(y - p))),
        'RMSE': float(np.sqrt(np.mean((y - p) ** 2))),
        'CPC': float(2 * np.sum(np.minimum(p, y)) / (np.sum(p) + np.sum(y))),
    }


def main():
    df = pd.read_csv(RESULTS / 'oof_predictions.csv')
    df['Pred_Ensemble'] = sum(df[f'Pred_{m}'] * w for m, w in PINNED_W.items())
    names = MODELS + ['Ensemble']
    y = df['True_Flow'].values

    print("=" * 78)
    print("PACKAGE 2 - LINEAR-SPACE METRICS")
    print("=" * 78)
    print(__doc__[__doc__.index('  CPC'):__doc__.index('In addition')].rstrip())
    print()

    rows = []
    print(f"{'Model':22s} {'R2_linear':>11s} {'MAE':>10s} {'RMSE':>10s} {'CPC':>8s}")
    print("-" * 66)
    for m in names:
        mt = metrics(y, df[f'Pred_{m}'].values)
        rows.append({'model': m, 'stratum': 'all', 'n': len(df), **mt})
        print(f"{m:22s} {mt['R2_linear']:11.4f} {mt['MAE']:10.3f} "
              f"{mt['RMSE']:10.3f} {mt['CPC']:8.4f}")

    # ---- by True_Flow quintile ---------------------------------------------
    edges = np.quantile(y, np.linspace(0, 1, 6))
    edges[0], edges[-1] = -np.inf, np.inf
    df['_q'] = pd.cut(df['True_Flow'], bins=edges, labels=range(1, 6),
                      include_lowest=True)
    print("\n" + "=" * 78)
    print("BY QUINTILE OF True_Flow")
    print("=" * 78)
    for q in range(1, 6):
        sub = df[df._q == q]
        ys = sub['True_Flow'].values
        print(f"\nQuintile {q}: n={len(sub)}  True_Flow range "
              f"[{ys.min():.4g}, {ys.max():.4g}]  mean={ys.mean():.4g}")
        print(f"  {'Model':22s} {'R2_linear':>11s} {'MAE':>10s} {'RMSE':>10s} {'CPC':>8s}")
        for m in names:
            mt = metrics(ys, sub[f'Pred_{m}'].values)
            rows.append({'model': m, 'stratum': f'flow_q{q}', 'n': len(sub),
                         'flow_lo': ys.min(), 'flow_hi': ys.max(), **mt})
            print(f"  {m:22s} {mt['R2_linear']:11.4f} {mt['MAE']:10.3f} "
                  f"{mt['RMSE']:10.3f} {mt['CPC']:8.4f}")

    pd.DataFrame(rows).to_csv(RESULTS / 'pkg2_linear_metrics.csv', index=False)
    print(f"\nWrote -> pkg2_linear_metrics.csv")


if __name__ == '__main__':
    main()
