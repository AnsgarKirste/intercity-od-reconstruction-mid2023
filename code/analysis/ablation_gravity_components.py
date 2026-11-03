"""
TASK 2 - Ablation of the gravity components in the ensemble.

Re-optimises the ensemble weights on the stored OOF predictions, WITHOUT any
retraining, for four model subsets:
    (a) all five models
    (b) without Gravity_extended
    (c) without Gravity Interaction
    (d) without both gravity models

Optimisation is byte-identical to main_extended.run_ensemble_optimization_experiment():
    loss        = mean_squared_error(log(y_true + 1e-6), log(max(pred, 1e-6)))
    constraint  = sum(w) == 1          (equality)
    bounds      = (0, 1) per weight    (non-negativity)
    method      = SLSQP, initial guess = uniform 1/n
No existing model logic is touched.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

EPS = 1e-6
ALL_MODELS = ['Gravity_extended', 'Gravity Interaction', 'XGBoost',
              'Random Forest', 'Gaussian Process']

VARIANTS = [
    ('a', 'all five models', ALL_MODELS),
    ('b', 'without Gravity_extended',
     [m for m in ALL_MODELS if m != 'Gravity_extended']),
    ('c', 'without Gravity Interaction',
     [m for m in ALL_MODELS if m != 'Gravity Interaction']),
    ('d', 'without both gravity models',
     [m for m in ALL_MODELS if m not in ('Gravity_extended', 'Gravity Interaction')]),
]


def calc_log_r2(y_t, y_p):
    """Identical to main_extended's calc_log_r2."""
    log_t = np.log(y_t + EPS)
    log_p = np.log(np.maximum(y_p, EPS))
    ss_res = np.sum((log_t - log_p) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    return 1 - (ss_res / ss_tot)


def optimise_weights(prediction_matrix, y_true):
    """Exact replica of the original SLSQP setup."""
    n_models = prediction_matrix.shape[1]

    def loss_func(weights):
        final_pred = np.dot(prediction_matrix, weights)
        final_pred = np.maximum(final_pred, 1e-6)
        log_true = np.log(y_true + 1e-6)
        log_pred = np.log(final_pred)
        return mean_squared_error(log_true, log_pred)

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n_models))
    initial_guess = [1 / n_models] * n_models
    opt = minimize(loss_func, initial_guess, method='SLSQP',
                   bounds=bounds, constraints=constraints)
    return opt.x


def main():
    oof_path = RESULTS / 'oof_predictions.csv'
    if not oof_path.exists():
        sys.exit(f"missing {oof_path} - run export_oof_predictions.py first")
    df = pd.read_csv(oof_path)
    y_true = df['True_Flow'].values

    print("=" * 78)
    print("TASK 2 - ENSEMBLE WEIGHT ABLATION OF THE GRAVITY COMPONENTS")
    print("=" * 78)
    print(f"OOF rows: {len(df)}  ({df['split_index'].nunique()} folds x "
          f"{len(df) // df['split_index'].nunique()} avg rows)")
    print("No retraining - weights are re-optimised on the stored OOF matrix.\n")

    rows = []
    baseline_r2 = None

    for key, label, models in VARIANTS:
        P = df[[f'Pred_{m}' for m in models]].values
        w = optimise_weights(P, y_true)
        ens = np.dot(P, w)
        r2 = calc_log_r2(y_true, ens)

        # per-fold spread of the ensemble built with these weights
        per_fold = df.groupby('split_index').apply(
            lambda g: calc_log_r2(
                g['True_Flow'].values,
                np.dot(g[[f'Pred_{m}' for m in models]].values, w)),
            include_groups=False)

        if key == 'a':
            baseline_r2 = r2
        delta = r2 - baseline_r2

        weights = {m: 0.0 for m in ALL_MODELS}
        weights.update(dict(zip(models, w)))

        rows.append({'variant': key, 'label': label,
                     'log_r2_pooled': r2, 'delta_vs_a': delta,
                     'log_r2_fold_mean': per_fold.mean(),
                     'log_r2_fold_std': per_fold.std(ddof=1),
                     **{f'w_{m}': weights[m] for m in ALL_MODELS}})

        print(f"({key}) {label}")
        print(f"     Log-R2 (pooled)   = {r2:.6f}    delta vs (a) = {delta:+.6f}")
        print(f"     Log-R2 (fold avg) = {per_fold.mean():.6f} +/- {per_fold.std(ddof=1):.6f}")
        print("     weights:")
        for m in ALL_MODELS:
            mark = '' if m in models else '   (excluded)'
            print(f"       {m:22s} {weights[m]:.4f}{mark}")
        print(f"     sum = {sum(weights.values()):.6f}\n")

    out = pd.DataFrame(rows)
    out_path = RESULTS / 'ablation_gravity_components.csv'
    out.to_csv(out_path, index=False)
    print(f"Wrote -> {out_path}")

    # sanity: variant (a) must reproduce the original ensemble run
    exp_r2, exp_w = 0.5513, [0.0993, 0.1394, 0.5736, 0.1588, 0.0289]
    a = out[out.variant == 'a'].iloc[0]
    got_w = [a[f'w_{m}'] for m in ALL_MODELS]
    ok = abs(a.log_r2_pooled - exp_r2) < 5e-4 and all(
        abs(g - e) < 5e-4 for g, e in zip(got_w, exp_w))
    print(f"\nVariant (a) reproduces the original ensemble run: {'YES' if ok else 'NO'}")
    print(f"  got      Log-R2={a.log_r2_pooled:.4f}  weights={[round(x, 4) for x in got_w]}")
    print(f"  expected Log-R2={exp_r2:.4f}  weights={exp_w}")


if __name__ == '__main__':
    main()
