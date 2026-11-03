"""
Conditioning of the ensemble weight optimisation.

Motivation: the pinned run and the first run produce near-identical OOF
predictions (individual Log-R2 differ by <= 0.0003) yet their XGBoost/Random
Forest weights differ by 0.135. This script measures how flat the ensemble
objective is along the XGBoost<->Random Forest trade-off, using the stored OOF
matrix of the first run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

import opportunity_models as om  # for calc_log_r2

MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost',
          'Random Forest', 'Gaussian Process']
W_RUN1 = np.array([0.09927255396892413, 0.13944294714964717,
                   0.5736150712188206, 0.15875461252148412, 0.028914815141124])
W_PINNED = np.array([0.0988, 0.1198, 0.4385, 0.3129, 0.0301])


def main():
    df = pd.read_csv(RESULTS / 'oof_predictions.csv')
    y = df['True_Flow'].values
    P = df[[f'Pred_{m}' for m in MODELS]].values

    print("=" * 76)
    print("CONDITIONING OF THE ENSEMBLE WEIGHT OPTIMISATION")
    print("=" * 76)

    lx = np.log(np.maximum(P[:, 2], 1e-6))
    lr = np.log(np.maximum(P[:, 3], 1e-6))
    print(f"Pearson r(log XGBoost, log Random Forest) on the OOF rows: "
          f"{np.corrcoef(lx, lr)[0, 1]:.5f}")
    print(f"Pearson r on raw scale:                                    "
          f"{np.corrcoef(P[:, 2], P[:, 3])[0, 1]:.5f}")

    r2_run1 = om.calc_log_r2(y, P @ W_RUN1)
    r2_pin = om.calc_log_r2(y, P @ W_PINNED)
    print(f"\nLog-R2 of the SAME OOF matrix under the two weight vectors:")
    print(f"  weights of 1st run : {r2_run1:.6f}")
    print(f"  weights of pinned  : {r2_pin:.6f}")
    print(f"  difference         : {r2_pin - r2_run1:+.6f}")

    # profile the XGB <-> RF trade-off, other three weights held at run-1 optimum
    pool = W_RUN1[2] + W_RUN1[3]
    print(f"\nProfile along the XGBoost<->Random Forest direction")
    print(f"(combined mass held at {pool:.4f}, other three weights fixed):")
    print(f"  {'w_XGB':>7s} {'w_RF':>7s} {'Log-R2':>10s} {'loss vs best':>14s}")
    best = -np.inf
    rows = []
    for t in np.linspace(0, 1, 41):
        w = W_RUN1.copy()
        w[2], w[3] = pool * t, pool * (1 - t)
        r2 = om.calc_log_r2(y, P @ w)
        rows.append((w[2], w[3], r2))
        best = max(best, r2)
    for wx, wr, r2 in rows[::4]:
        print(f"  {wx:7.4f} {wr:7.4f} {r2:10.6f} {r2 - best:+14.6f}")

    within = [(wx, wr) for wx, wr, r2 in rows if best - r2 <= 5e-4]
    if within:
        print(f"\n  Weights within 0.0005 Log-R2 of the optimum:")
        print(f"    w_XGB from {min(w[0] for w in within):.4f} to "
              f"{max(w[0] for w in within):.4f}  "
              f"(span {max(w[0] for w in within) - min(w[0] for w in within):.4f})")
        print(f"    w_RF  from {min(w[1] for w in within):.4f} to "
              f"{max(w[1] for w in within):.4f}")
    within2 = [(wx, wr) for wx, wr, r2 in rows if best - r2 <= 5e-3]
    if within2:
        print(f"  Weights within 0.005 Log-R2 of the optimum:")
        print(f"    w_XGB from {min(w[0] for w in within2):.4f} to "
              f"{max(w[0] for w in within2):.4f}  "
              f"(span {max(w[0] for w in within2) - min(w[0] for w in within2):.4f})")

    out = pd.DataFrame(rows, columns=['w_xgboost', 'w_random_forest', 'log_r2'])
    out.to_csv(RESULTS / 'weight_stability_profile.csv', index=False)
    print(f"\nWrote -> {RESULTS / 'weight_stability_profile.csv'}")


if __name__ == '__main__':
    main()
