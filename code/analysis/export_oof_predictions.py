"""
TASK 1 - Persist the out-of-fold (OOF) predictions of the ENSEMBLE OPTIMIZATION
EXPERIMENT to results/oof_predictions.csv.

This file does NOT modify any existing model logic. It re-runs the exact CV loop
of main_extended.run_ensemble_optimization_experiment() and additionally records
the identifying columns (origin/destination city, fold, repeat) that the original
loop discards.

REPRODUCIBILITY NOTE (important):
    main_extended.add_reverse_flow_feature() draws its 93% feature-dropout mask
    from the *global* numpy RNG (np.random.choice, unseeded). The original run is
    only deterministic because splitter.prepare_splits() calls np.random.seed(42)
    just before the loop (data_splitter_extended.py:119).
    Therefore the sequence of RNG-consuming calls below must stay byte-identical
    to the original:
        prepare_splits(...)                      -> seeds global RNG with 42
        for each of the 50 folds:
            add_reverse_flow_feature(train, 0.93)   -> 1 np.random.choice
            add_reverse_flow_feature(val,   0.93)   -> 1 np.random.choice
    The 5 model fits consume no global numpy randomness (sklearn/xgboost build
    their own RandomState from the int random_state=42).
    Validation: the 5 pooled Log-R2 values printed at the end must match the
    previously reproduced run (0.4789 / 0.4824 / 0.5379 / 0.5252 / 0.4312).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()


import numpy as np
import pandas as pd

import data_splitter_extended as splitter
import gravity_model_extended
import gravity_model_interactions
import xgboost_model
import random_forest_model
import gaussian_process_model
from main_extended import add_reverse_flow_feature

# Identical configuration to run_ensemble_optimization_experiment()
N_SPLITS = 10
N_REPEATS = 5
RANDOM_STATE = 42

MODELS_TO_STACK = [
    ('Gravity_extended', gravity_model_extended, 'none'),
    ('Gravity Interaction', gravity_model_interactions, 'none'),
    ('XGBoost', xgboost_model, 'log'),
    ('Random Forest', random_forest_model, 'log'),
    ('Gaussian Process', gaussian_process_model, 'none'),
]

EPS = 1e-6


def calc_log_r2(y_t, y_p):
    """Identical to main_extended.run_ensemble_optimization_experiment.calc_log_r2."""
    log_t = np.log(y_t + EPS)
    log_p = np.log(np.maximum(y_p, EPS))
    ss_res = np.sum((log_t - log_p) ** 2)
    ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
    return 1 - (ss_res / ss_tot)


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("TASK 1 - EXPORT OOF PREDICTIONS (5x repeated 10-fold, random_state=42)")
    print("=" * 78)

    # --- Data: same two calls, same order as the original -------------------
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=RANDOM_STATE)
    train_df_full = full_df[full_df['mid_count'] > 0].reset_index(drop=True)

    splits = splitter.generate_repeated_kfold_splits(
        train_df_full,
        n_splits=N_SPLITS,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
    )
    print(f"Observed pairs: {len(train_df_full)} | folds: {len(splits)}")

    # --- Containers ---------------------------------------------------------
    oof_data = {'True_Flow': []}
    for name, _, _ in MODELS_TO_STACK:
        oof_data[f'Pred_{name}'] = []
    # extra identifying / feature columns (do not touch the RNG). The exact
    # record count per cell (mid_count) is deliberately not exported, because
    # this file is part of the public repository.
    meta = {k: [] for k in ('split_index', 'repeat_id', 'fold_id',
                            'origin_city', 'destination_city',
                            'distance_km', 'population_i', 'population_j')}

    for i, (train_idx, val_idx) in enumerate(splits):
        fold_train = train_df_full.iloc[train_idx].reset_index(drop=True)
        fold_val = train_df_full.iloc[val_idx].reset_index(drop=True)

        oof_data['True_Flow'].extend(fold_val['weighted_sum'].values)

        # --- identifiers for this fold (RepeatedKFold order: repeat-major) ---
        n_val = len(fold_val)
        meta['split_index'].extend([i + 1] * n_val)
        meta['repeat_id'].extend([i // N_SPLITS + 1] * n_val)
        meta['fold_id'].extend([i % N_SPLITS + 1] * n_val)
        meta['origin_city'].extend(fold_val['origin_city'].values)
        meta['destination_city'].extend(fold_val['destination_city'].values)
        meta['distance_km'].extend(fold_val['distance_km'].values)
        meta['population_i'].extend(fold_val['population_origin'].values)
        meta['population_j'].extend(fold_val['population_dest'].values)

        # --- RNG-consuming calls: exact original order ----------------------
        fold_train_enriched = add_reverse_flow_feature(fold_train, fold_train, mask_prob=0.93)
        fold_val_enriched = add_reverse_flow_feature(fold_val, fold_train, mask_prob=0.93)

        print(f"  Processing Fold {i + 1}/{len(splits)}...", end='\r')

        for name, module, strategy in MODELS_TO_STACK:
            model = module.fit(fold_train_enriched, weight_strategy=strategy)
            preds = module.predict(model, fold_val_enriched)
            oof_data[f'Pred_{name}'].extend(preds)

    print("\n  Cross-Validation Complete.")

    # --- Assemble -----------------------------------------------------------
    df = pd.DataFrame({**meta, **oof_data})
    df['gravity'] = (df['population_i'] * df['population_j']) / df['distance_km']

    col_order = (['split_index', 'repeat_id', 'fold_id',
                  'origin_city', 'destination_city', 'True_Flow']
                 + [f'Pred_{n}' for n, _, _ in MODELS_TO_STACK]
                 + ['distance_km', 'population_i', 'population_j', 'gravity'])
    df = df[col_order]

    out = RESULTS / 'oof_predictions.csv'
    df.to_csv(out, index=False)
    print(f"\nWrote {len(df)} rows x {df.shape[1]} cols -> {out}")

    # --- Validation against the previously reproduced run -------------------
    y_true = df['True_Flow'].values
    print("\nPooled Log-R2 (must match the earlier reproduction):")
    expected = {'Gravity_extended': 0.4789, 'Gravity Interaction': 0.4824,
                'XGBoost': 0.5379, 'Random Forest': 0.5252,
                'Gaussian Process': 0.4312}
    ok = True
    for name, _, _ in MODELS_TO_STACK:
        r2 = calc_log_r2(y_true, df[f'Pred_{name}'].values)
        flag = abs(r2 - expected[name]) < 5e-4
        ok &= flag
        print(f"  {name:22s} {r2:.6f}  (expected {expected[name]:.4f})  "
              f"{'OK' if flag else '<-- MISMATCH'}")
    print(f"\nRNG-identical replication: {'YES' if ok else 'NO'}")
    print(f"Runtime: {(time.time() - t0) / 60:.1f} min")


if __name__ == '__main__':
    main()
