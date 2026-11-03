"""
Main Extended - Simple orchestrator for gravity model experiments

This script:
1. Loops over different split configurations OR data availability levels
2. Calls data_splitter to get train/val data
3. Calls MULTIPLE gravity models to compare them
4. Calls results_visualizer to report results

Design: As simple as possible - just calls other modules.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import RESULTS, add_modules_to_path
add_modules_to_path()

import data_splitter_extended as splitter
import gravity_model_basic
import gravity_model_extended
import gravity_model_interactions
import results_visualizer
import xgboost_model
import gaussian_process_model
import poisson_regression_model
import random_forest_model
import numpy as np
import pandas as pd


def run_train_size_experiments():
    """
    Original experiment mode: Vary training/validation split ratio.
    Tests how model performance changes with different train/val ratios.
    """
    print("=" * 80)
    print("EXPERIMENT MODE: VARYING TRAIN/VAL SPLIT RATIO")
    print("=" * 80)

    # Configuration
    # Range from 20% to 40% with high detail (0.5% steps)
    train_size_configurations = [i/1000 for i in range(100, 401, 5)]  # 0.200, 0.205, ..., 0.400
    number_of_repeats = 10
    random_seeds = [i*10 for i in range(number_of_repeats)]

    models_to_test = [
        ('Basic (Pop+Dist only)', gravity_model_basic),
        ('Extended Features', gravity_model_extended),
        ('With Interactions', gravity_model_interactions),
        # ('XGBoost', xgboost_model),
        # ('Poisson Regression', poisson_regression_model),
        # ('Random Forest', random_forest_model),
        # ('Gaussian Process', gaussian_process_model)
    ]

    weight_strategies_to_test = ['none']
    # weight_strategies_to_test = ['none', 'linear', 'sqrt', 'log']

    print(f"\nConfiguration:")
    print(f"  Training sizes: {len(train_size_configurations)} configurations (20% to 40%)")
    print(f"  Repeats per configuration: {number_of_repeats}")
    print(f"  Models to test: {[name for name, _ in models_to_test]}")
    print(f"  Weight strategies to test: {weight_strategies_to_test}")

    all_results = []
    total_experiments = len(train_size_configurations) * number_of_repeats * len(models_to_test) * len(weight_strategies_to_test)
    experiment_counter = 0

    for weight_strategy in weight_strategies_to_test:
        print(f"\n{'='*80}")
        print(f"TESTING WEIGHT STRATEGY: {weight_strategy.upper()}")
        print(f"{'='*80}")

        for train_size in train_size_configurations:
            print(f"\nTesting {int(round(train_size*100))}/{int(round((1-train_size)*100))} split...")

            for repeat, random_seed in enumerate(random_seeds):
                train_df, val_df, _ = splitter.prepare_splits(
                    train_size=train_size,
                    random_state=random_seed
                )

                for model_name, model_module in models_to_test:
                    experiment_counter += 1
                    # Less verbose output to avoid spamming the console
                    if repeat % 10 == 0:
                         print(f"  [{experiment_counter}/{total_experiments}] {model_name} - Repeat {repeat + 1}...")

                    model = model_module.fit(train_df, weight_strategy=weight_strategy)
                    result = model_module.evaluate(model, val_df, weight_strategy=weight_strategy)

                    result['train_size'] = train_size
                    result['random_seed'] = random_seed
                    result['n_train'] = len(train_df)
                    result['n_val'] = len(val_df)
                    result['model_name'] = model_name
                    result['weight_strategy'] = weight_strategy
                    result['experiment_type'] = 'train_size'

                    all_results.append(result)

    return all_results


def run_data_availability_experiments():
    """
    New experiment mode: Vary the amount of available data.
    Keeps train/val split fixed at 74%/26%, varies total data available.
    """
    print("=" * 80)
    print("EXPERIMENT MODE: VARYING DATA AVAILABILITY")
    print("=" * 80)

    # Configuration
    fixed_train_size = 0.74  # Fixed 74/26 split
    data_availability_levels = [i/100 for i in range(100, 20, -1)]  # 100%, 95%, 90%, ..., 25%
    number_of_repeats = 1000
    random_seeds = [i*10 for i in range(number_of_repeats)]

    models_to_test = [
        ('Basic (Pop+Dist only)', gravity_model_basic),
        ('Extended Features', gravity_model_extended),
        ('With Interactions', gravity_model_interactions),
        # ('XGBoost', xgboost_model),
        # ('Poisson Regression', poisson_regression_model),
        # ('Random Forest', random_forest_model),
        # ('Gaussian Process', gaussian_process_model)
    ]

    weight_strategies_to_test = ['none']
    # weight_strategies_to_test = ['none', 'linear', 'sqrt', 'log']

    print(f"\nConfiguration:")
    print(f"  Fixed train/val split: {int(round(fixed_train_size*100))}/{int(round((1-fixed_train_size)*100))}")
    print(f"  Data availability levels: {len(data_availability_levels)} ({int(data_availability_levels[0]*100)}% down to {int(data_availability_levels[-1]*100)}%)")
    print(f"  Repeats per configuration: {number_of_repeats}")
    print(f"  Models to test: {[name for name, _ in models_to_test]}")
    print(f"  Weight strategies to test: {weight_strategies_to_test}")

    all_results = []
    total_experiments = len(data_availability_levels) * number_of_repeats * len(models_to_test) * len(weight_strategies_to_test)
    experiment_counter = 0

    for weight_strategy in weight_strategies_to_test:
        print(f"\n{'='*80}")
        print(f"TESTING WEIGHT STRATEGY: {weight_strategy.upper()}")
        print(f"{'='*80}")

        for data_avail in data_availability_levels:
            print(f"\nTesting with {int(data_avail*100)}% data availability...")

            for repeat, random_seed in enumerate(random_seeds):
                train_df, val_df, _ = splitter.prepare_splits(
                    train_size=fixed_train_size,
                    random_state=random_seed,
                    data_availability=data_avail
                )

                for model_name, model_module in models_to_test:
                    experiment_counter += 1
                    print(f"  [{experiment_counter}/{total_experiments}] {model_name} ({weight_strategy}) - {int(data_avail*100)}% data, Repeat {repeat + 1}...", end=" ")

                    model = model_module.fit(train_df, weight_strategy=weight_strategy)
                    result = model_module.evaluate(model, val_df, weight_strategy=weight_strategy)

                    result['data_availability'] = data_avail
                    result['train_size'] = fixed_train_size
                    result['random_seed'] = random_seed
                    result['n_train'] = len(train_df)
                    result['n_val'] = len(val_df)
                    result['model_name'] = model_name
                    result['weight_strategy'] = weight_strategy
                    result['experiment_type'] = 'data_availability'

                    all_results.append(result)
                    print(f"R² = {result['r_squared']:.4f}")

    return all_results


def run_combined_experiments():
    """
    Mode 3: Vary BOTH data availability AND train/val split.
    Creates a 2D grid of experiments for 3D visualization.
    """
    print("=" * 80)
    print("EXPERIMENT MODE: COMBINED (Data Availability × Train/Val Split)")
    print("=" * 80)

    # Configuration: Grid of experiments
    data_availability_levels = [i/100 for i in range(100, 10, -5)]  # 100%, 99%, 98%, ..., 10%
    train_size_levels = [i/100 for i in range(80, 10, -5)]  # 80%, 79%, 78%, ..., 26%
    number_of_repeats = 10
    random_seeds = [i*10 for i in range(number_of_repeats)]

    # Only test one weight strategy to keep it simple (or one model)
    # For 3D plots, we'll do one plot per model with no weighting
    models_to_test = [
        #('Basic (Pop+Dist only)', gravity_model_basic),
        #('Extended Features', gravity_model_extended),
        #('With Interactions', gravity_model_interactions),
        #('XGBoost', xgboost_model),
        #('Random Forest', random_forest_model),
        # ('Poisson Regression', poisson_regression_model),
        ('Gaussian Process', gaussian_process_model),
    ]
    weight_strategy = 'none'  # Fixed weight strategy for 3D visualization

    print(f"\nConfiguration:")
    print(f"  Data availability levels: {len(data_availability_levels)} ({[int(x*100) for x in data_availability_levels]}%)")
    print(f"  Train/val split levels: {len(train_size_levels)} ({[int(x*100) for x in train_size_levels]}%)")
    print(f"  Repeats per configuration: {number_of_repeats}")
    print(f"  Models to test: {[name for name, _ in models_to_test]}")
    print(f"  Weight strategy: {weight_strategy}")

    all_results = []
    total_experiments = len(data_availability_levels) * len(train_size_levels) * number_of_repeats * len(models_to_test)
    experiment_counter = 0

    for data_avail in data_availability_levels:
        print(f"\n{'='*80}")
        print(f"DATA AVAILABILITY: {int(data_avail*100)}%")
        print(f"{'='*80}")

        for train_size in train_size_levels:
            print(f"\nTesting {int(round(train_size*100))}/{int(round((1-train_size)*100))} split with {int(round(data_avail*100))}% data...")

            for repeat, random_seed in enumerate(random_seeds):
                train_df, val_df, _ = splitter.prepare_splits(
                    train_size=train_size,
                    random_state=random_seed,
                    data_availability=data_avail
                )

                for model_name, model_module in models_to_test:
                    experiment_counter += 1
                    print(f"  [{experiment_counter}/{total_experiments}] {model_name} - Repeat {repeat + 1}...", end=" ")

                    model = model_module.fit(train_df, weight_strategy=weight_strategy)
                    result = model_module.evaluate(model, val_df, weight_strategy=weight_strategy)

                    result['data_availability'] = data_avail
                    result['train_size'] = train_size
                    result['random_seed'] = random_seed
                    result['n_train'] = len(train_df)
                    result['n_val'] = len(val_df)
                    result['n_total'] = len(train_df) + len(val_df)  # Total available samples
                    result['model_name'] = model_name
                    result['weight_strategy'] = weight_strategy
                    result['experiment_type'] = 'combined_3d'

                    all_results.append(result)
                    print(f"R² = {result['r_squared']:.4f}")

    return all_results


def run_prediction_correlation_experiment():
    """
    Mode 4: Compare correlation of predictions between machine learning models.
    Updated Logic:
    1. Train on ALL available data (mid_count > 0).
    2. Predict on Prediction Set (mid_count == 0).
    3. For stochastic models (RF, XGB), repeat N times and average predictions to reduce variance.
    4. For deterministic models, run once.
    5. Calculate and save correlation of predictions (on prediction set only).
    """
    print("=" * 80)
    print("EXPERIMENT MODE: MODEL PREDICTION CORRELATION (FULL DATA)")
    print("=" * 80)

    number_of_repeats = 100 # For stochastic models
    random_seeds = [i*10 for i in range(number_of_repeats)]

    # Format: (Name, Module, Is_Stochastic)
    models_to_test = [
        ('Basic (Pop+Dist only)', gravity_model_basic, False),
        ('Extended Features', gravity_model_extended, False),
        ('With Interactions', gravity_model_interactions, False),
        ('Poisson Regression', poisson_regression_model, False),
        # The Gaussian Process optimizer uses a fixed random_state, so a
        # single run is reproducible and it is treated as deterministic here.
        ('Gaussian Process', gaussian_process_model, False),
        ('XGBoost', xgboost_model, True),
        ('Random Forest', random_forest_model, True),
    ]

    print(f"\nConfiguration:")
    print(f"  Training Data: ALL available (mid_count > 0)")
    print(f"  Target: Prediction Set (mid_count == 0)")
    print(f"  Repeats for Stochastic Models: {number_of_repeats} (averaged)")
    print(f"  Models: {[name for name, _, _ in models_to_test]}")

    # 1. Load Data: only the merged full table is needed, the split is ignored
    _, _, full_df = splitter.prepare_splits(train_size=0.5, random_state=42)

    # Split into Train (Available) and Prediction (Missing)
    train_df = full_df[full_df['mid_count'] > 0].reset_index(drop=True)
    prediction_df = full_df[full_df['mid_count'] == 0].reset_index(drop=True)

    print(f"\nData Stats:")
    print(f"  Training Rows: {len(train_df)}")
    print(f"  Prediction Rows: {len(prediction_df)}")

    # --- ENRICH DATA WITH REVERSE FLOW (ROBUST STRATEGY) ---
    # 1. Train: Mask 93% to force model to learn from sparse data
    train_df_enriched = add_reverse_flow_feature(train_df, train_df, mask_prob=0.93)

    # 2. Prediction: Use Natural availability (0% mask) to leverage whatever data exists
    prediction_df_enriched = add_reverse_flow_feature(prediction_df, train_df, mask_prob=0.0)

    final_predictions = {}

    for model_name, model_module, is_stochastic in models_to_test:
        print(f"\nProcessing {model_name}...")

        # Determine weight strategy
        weight_strategy = 'none'
        if 'XGBoost' in model_name or 'Random Forest' in model_name:
            weight_strategy = 'log'
            print(f"  Using weight strategy: {weight_strategy}")

        if not is_stochastic:
            # DETERMINISTIC MODEL: Run once
            print(f"  Training deterministic model...")
            try:
                model = model_module.fit(train_df_enriched, weight_strategy=weight_strategy)
                preds = model_module.predict(model, prediction_df_enriched)
                final_predictions[model_name] = preds
                print("  Done.")
            except Exception as e:
                print(f"  FAILED: {str(e)}")

        else:
            # STOCHASTIC MODEL: Run multiple times and average
            print(f"  Training stochastic model ({number_of_repeats} repeats)...")
            accumulated_preds = np.zeros(len(prediction_df))
            success_count = 0

            for i, seed in enumerate(random_seeds):
                try:
                    # Pass the seed only to fit functions that accept one
                    # (XGBoost and Random Forest); the others are deterministic.
                    import inspect
                    sig = inspect.signature(model_module.fit)
                    if 'random_state' in sig.parameters:
                        model = model_module.fit(train_df_enriched, weight_strategy=weight_strategy, random_state=seed)
                    else:
                        model = model_module.fit(train_df_enriched, weight_strategy=weight_strategy)

                    preds = model_module.predict(model, prediction_df_enriched)
                    accumulated_preds += preds
                    success_count += 1
                    print(f"    Repeat {i+1}/{number_of_repeats} done", end='\r')

                except Exception as e:
                    print(f"    Repeat {i+1} failed: {str(e)}")

            if success_count > 0:
                final_predictions[model_name] = accumulated_preds / success_count
                print(f"\n  Average calculated over {success_count} runs.")
            else:
                 print(f"\n  All runs failed for {model_name}.")

    # 3. Calculate Correlations
    print("\nCalculating Correlations...")
    df_preds = pd.DataFrame(final_predictions)

    # Calculate correlation matrix (Pearson)
    correlation_matrix = df_preds.corr()

    print("\nCorrelation Matrix on Prediction Set (Unknowns):")
    print(correlation_matrix)

    output_dir = RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / 'model_correlations_prediction_set.csv'
    correlation_matrix.to_csv(output_file)
    print(f"\nSaved correlation matrix to: {output_file}")

    return [] # Return empty list


def run_ensemble_optimization_experiment():
    """
    Runs Repeated K-Fold CV to generate Out-Of-Fold (OOF) predictions,
    optimizes ensemble weights using Constrained Least Squares,
    calculates validation scores, and predicts the final missing OD pairs.
    """
    from scipy.optimize import minimize
    from sklearn.metrics import mean_squared_error

    print("=" * 80)
    print("ENSEMBLE OPTIMIZATION EXPERIMENT (STACKING)")
    print("=" * 80)

    # 1. Configuration
    # ----------------
    n_splits = 10
    n_repeats = 5  # 5 repeats of 10-fold = 50 total training rounds per model

    # Define models: (Display Name, Module, Weight Strategy)
    models_to_stack = [
        ('Gravity_extended', gravity_model_extended, 'none'),
        ('Gravity Interaction', gravity_model_interactions, 'none'),
        ('XGBoost', xgboost_model, 'log'),
        ('Random Forest', random_forest_model, 'log'),
        ('Gaussian Process', gaussian_process_model, 'none'),
    ]

    print(f"Configuration:")
    print(f"  Scheme: {n_repeats}x Repeated {n_splits}-Fold Cross-Validation")
    print(f"  Models: {[m[0] for m in models_to_stack]}")

    # 2. Prepare Data
    # ----------------
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=42)

    # Separate Training (Observed) and Prediction (Missing) sets
    train_df_full = full_df[full_df['mid_count'] > 0].reset_index(drop=True)
    pred_df_final = full_df[full_df['mid_count'] == 0].reset_index(drop=True)

    # 3. Generate OOF Predictions
    # ---------------------------
    # Container for meta-data: True Values and Predictions from each model
    oof_data = {'True_Flow': []}
    for name, _, _ in models_to_stack:
        oof_data[f'Pred_{name}'] = []

    splits = splitter.generate_repeated_kfold_splits(
        train_df_full,
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=42
    )

    print(f"\nStarting Cross-Validation Loop ({len(splits)} total folds)...")

    for i, (train_idx, val_idx) in enumerate(splits):
        fold_train = train_df_full.iloc[train_idx].reset_index(drop=True)
        fold_val = train_df_full.iloc[val_idx].reset_index(drop=True)

        oof_data['True_Flow'].extend(fold_val['weighted_sum'].values)

        # Train: Mask 93% (Robustness)
        fold_train_enriched = add_reverse_flow_feature(fold_train, fold_train, mask_prob=0.93)
        # Validation: Mask 93% (simulates the sparsity of the imputation target)
        # Note: We derive features from fold_train to prevent leakage
        fold_val_enriched = add_reverse_flow_feature(fold_val, fold_train, mask_prob=0.93)

        print(f"  Processing Fold {i+1}/{len(splits)}...", end='\r')

        for name, module, strategy in models_to_stack:
            model = module.fit(fold_train_enriched, weight_strategy=strategy)
            preds = module.predict(model, fold_val_enriched)
            oof_data[f'Pred_{name}'].extend(preds)

    print(f"\n  Cross-Validation Complete.")

    meta_df = pd.DataFrame(oof_data)

    # 4. Score Individual Models
    # --------------------------
    print(f"\nCalculating Individual Model Performance...")
    y_true = meta_df['True_Flow'].values
    comparison_results = {} # Store R2 scores here

    # Define helper for Log R2 (consistent with gravity utils)
    def calc_log_r2(y_t, y_p):
        EPS = 1e-6
        log_t = np.log(y_t + EPS)
        log_p = np.log(np.maximum(y_p, EPS)) # Clip negative preds
        ss_res = np.sum((log_t - log_p) ** 2)
        ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
        return 1 - (ss_res / ss_tot)

    for name, _, _ in models_to_stack:
        r2 = calc_log_r2(y_true, meta_df[f'Pred_{name}'].values)
        comparison_results[name] = r2
        print(f"  {name:25s}: Log-R² = {r2:.4f}")

    # 5. Optimize Weights & Score Ensemble
    # ------------------------------------
    print(f"\nOptimizing Ensemble Weights...")

    prediction_matrix = meta_df[[f'Pred_{m[0]}' for m in models_to_stack]].values
    n_models = len(models_to_stack)

    # Objective: Minimize MSE in LOG SPACE (Standard for Gravity Models)
    def loss_func(weights):
        final_pred = np.dot(prediction_matrix, weights)
        # Ensure positive predictions for log
        final_pred = np.maximum(final_pred, 1e-6)

        log_true = np.log(y_true + 1e-6)
        log_pred = np.log(final_pred)
        return mean_squared_error(log_true, log_pred)

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n_models))
    initial_guess = [1/n_models] * n_models

    opt_result = minimize(loss_func, initial_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    optimal_weights = opt_result.x

    ensemble_preds = np.dot(prediction_matrix, optimal_weights)
    ensemble_r2 = calc_log_r2(y_true, ensemble_preds)
    comparison_results['Ensemble'] = ensemble_r2

    print(f"\n{'='*40}")
    print(f"RESULTS:")
    print(f"{'='*40}")
    print(f"  Ensemble OOF Log-R²: {ensemble_r2:.4f}")
    best_single = max([v for k,v in comparison_results.items() if k!='Ensemble'])
    print(f"  Improvement over best single model: {ensemble_r2 - best_single:.4f}")

    print(f"\n  Optimal Weights:")
    for (name, _, _), weight in zip(models_to_stack, optimal_weights):
        print(f"    {name:25s}: {weight:.4f}")

    # 7. Final Prediction (Only now do we retrain)
    # --------------------------------------------
    print(f"\nGenerating Final Imputation (Retraining on full data)...")

    # Train: Mask 93% (Robustness)
    full_train_enriched = add_reverse_flow_feature(train_df_full, train_df_full, mask_prob=0.93)
    # Predict: Natural 0% (Availability)
    final_pred_enriched = add_reverse_flow_feature(pred_df_final, train_df_full, mask_prob=0.0)

    final_preds_accumulated = np.zeros(len(pred_df_final))

    for (name, module, strategy), weight in zip(models_to_stack, optimal_weights):
        if weight < 0.001: continue

        full_model = module.fit(full_train_enriched, weight_strategy=strategy)
        preds = module.predict(full_model, final_pred_enriched)
        final_preds_accumulated += preds * weight

    pred_df_final['predicted_flow'] = final_preds_accumulated

    output_dir = RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_df_final[['origin_city', 'destination_city', 'distance_km', 'predicted_flow']].to_csv(
        output_dir / 'final_imputed_matrix.csv', index=False
    )

    return optimal_weights, comparison_results


def add_reverse_flow_feature(df_to_enrich, source_df_with_flows, mask_prob=0.0):
    """
    Adds 'reverse_flow' feature to df_to_enrich by looking up flows from source_df_with_flows.

    Args:
        df_to_enrich: DataFrame to add the feature to (can be train or test).
        source_df_with_flows: DataFrame containing the 'truth' (weighted_sum).
        mask_prob: Probability (0.0 to 1.0) to artificially hide the reverse flow
                   even if it exists. Used to simulate the sparsity of the prediction set.

    Returns:
        DataFrame with added 'reverse_flow' column.
    """
    # Create a lookup dictionary for (origin, dest) -> weighted_sum
    # Only consider rows where we have actual data (mid_count > 0)
    known_flows = source_df_with_flows[source_df_with_flows['mid_count'] > 0]

    # Create dictionary: {(Origin, Dest): Flow}
    flow_lookup = dict(zip(zip(known_flows['origin_city'], known_flows['destination_city']),
                           known_flows['weighted_sum']))

    # Helper to lookup reverse
    def get_reverse_flow(row):
        # Look for (Dest, Origin) in the lookup
        reverse_key = (row['destination_city'], row['origin_city'])
        return flow_lookup.get(reverse_key, 0.0)

    df_out = df_to_enrich.copy()
    reverse_values = df_out.apply(get_reverse_flow, axis=1).values.copy()

    # Apply Masking (Feature Dropout)
    if mask_prob > 0:
        # Identify indices where we actually found flow
        found_indices = np.where(reverse_values > 0)[0]
        n_found = len(found_indices)

        # Decide which ones to mask
        # We want to mask 'mask_prob' portion of them
        # np.random.choice to pick indices to zero out
        n_mask = int(n_found * mask_prob)
        if n_mask > 0:
            mask_indices = np.random.choice(found_indices, n_mask, replace=False)
            reverse_values[mask_indices] = 0.0

    df_out['reverse_flow'] = reverse_values

    return df_out


def run_reverse_flow_experiment():
    """
    Experiment: Test impact of adding 'reverse_flow' feature (known travel in opposite direction).
    Models: XGBoost, Random Forest.

    Uses 5-Fold Cross-Validation with strict leakage prevention.
    The 'reverse_flow' feature for validation data is ONLY derived from the training fold.
    """
    from sklearn.model_selection import RepeatedKFold

    print("=" * 80)
    print("EXPERIMENT: REVERSE FLOW FEATURE IMPACT (5-Fold CV)")
    print("=" * 80)

    # 1. Load Data
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=42)

    # Filter to only known data for training/validation
    known_data = full_df[full_df['mid_count'] > 0].reset_index(drop=True)

    # 2. Setup Cross-Validation
    n_splits = 10
    n_repeats = 100
    kf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    print(f"Starting {n_repeats}x Repeated {n_splits}-Fold Cross-Validation (Total {n_splits*n_repeats} runs)...")

    # Structure: {'ModelName': {'Baseline': [], 'WithFeature': [], 'MaskedFeature': [], 'Ideal': []}}
    results = {
        'XGBoost': {'Baseline': [], 'WithFeature': [], 'MaskedFeature': [], 'Ideal': []},
        'Random Forest': {'Baseline': [], 'WithFeature': [], 'MaskedFeature': [], 'Ideal': []}
    }

    # Models to test
    models_to_test = [
        ('XGBoost', xgboost_model),
        ('Random Forest', random_forest_model)
    ]

    for i, (train_idx, val_idx) in enumerate(kf.split(known_data)):
        print(f"\n  Processing Fold {i+1}/{n_splits*n_repeats}...", end='\r')

        train_fold = known_data.iloc[train_idx].reset_index(drop=True)
        val_fold = known_data.iloc[val_idx].reset_index(drop=True)

        # --- PREPARE DATA ---

        # 1. Enriched (Natural Availability)
        # ----------------------------------
        # Train on full connections, Val on connections present in Train
        # print(f"    Preparing Natural Features...")
        train_fold_enriched = add_reverse_flow_feature(train_fold, train_fold, mask_prob=0.0)
        val_fold_enriched = add_reverse_flow_feature(val_fold, train_fold, mask_prob=0.0)

        # 1b. Ideal Subset (100% Availability)
        # Restrict the validation set to rows with a known reverse flow
        val_fold_ideal = val_fold_enriched[val_fold_enriched['reverse_flow'] > 0].reset_index(drop=True)
        # print(f"    Ideal Subset: Evaluated on {len(val_fold_ideal)}/{len(val_fold)} rows where reverse flow is known.")

        # 2. Masked (Simulated Prediction Sparsity)
        # -----------------------------------------
        # Apply heavy masking to TRAINING only.
        # print(f"    Preparing Masked Features (Simulating sparse deployment)...")
        train_fold_masked = add_reverse_flow_feature(train_fold, train_fold, mask_prob=0.93)
        val_fold_masked = val_fold_enriched.copy()

        # 3. Baseline
        cols_to_drop = ['reverse_flow'] if 'reverse_flow' in train_fold.columns else []
        train_fold_base = train_fold.drop(columns=cols_to_drop, errors='ignore')
        val_fold_base = val_fold.drop(columns=cols_to_drop, errors='ignore')


        for name, module in models_to_test:
            # A. Baseline
            model_base = module.fit(train_fold_base, weight_strategy='log')
            eval_base = module.evaluate(model_base, val_fold_base)
            results[name]['Baseline'].append(eval_base['r_squared'])

            # B. With Feature (Natural)
            model_rev = module.fit(train_fold_enriched, weight_strategy='log')
            eval_rev = module.evaluate(model_rev, val_fold_enriched)
            results[name]['WithFeature'].append(eval_rev['r_squared'])

            # C. Ideal (Subset of B)
            # Evaluate the SAME model from B, but on the perfect subset
            eval_ideal = module.evaluate(model_rev, val_fold_ideal)
            results[name]['Ideal'].append(eval_ideal['r_squared'])

            # D. With Masking (Robust)
            model_mask = module.fit(train_fold_masked, weight_strategy='log')
            eval_mask = module.evaluate(model_mask, val_fold_masked)
            results[name]['MaskedFeature'].append(eval_mask['r_squared'])

    # 3. Summary
    print("\n" + "=" * 100)
    print("RESULTS SUMMARY (Average Log-R² over 10 x 10-Fold Cross-Validation)")
    print("=" * 100)
    print(f"{'Model':<15} | {'Baseline':<10} | {'Natural':<10} | {'Ideal(100%)':<12} | {'Masked(93%)':<12}")
    print("-" * 80)

    final_results = []

    for name in results:
        avg_base = np.mean(results[name]['Baseline'])
        avg_feat = np.mean(results[name]['WithFeature'])
        avg_ideal = np.mean(results[name]['Ideal'])
        avg_mask = np.mean(results[name]['MaskedFeature'])

        print(f"{name:<15} | {avg_base:.4f}     | {avg_feat:.4f}    | {avg_ideal:.4f}       | {avg_mask:.4f}")

        final_results.append({
            'Model': name,
            'Baseline R2': avg_base,
            'With Feature R2': avg_feat,
            'Ideal R2': avg_ideal,
            'Masked R2': avg_mask
        })

    return final_results

def predict_missing_with_reverse_flow():
    """
    Identifies zero entries in the matrix (missing data) that have a known 'reverse flow'
    (i.e., we know the travel from B->A but A->B is missing).

    Predicts these specific entries using a 50/50 ensemble of Random Forest and XGBoost,
    trained on the full available dataset.
    """
    print("=" * 80)
    print("PREDICTING MISSING ENTRIES WITH KNOWN REVERSE FLOW")
    print("=" * 80)

    # 1. Prepare Data
    # Get all data (Train + Prediction sets)
    # We use prepare_splits with train_size=1.0 just to get the 'full_df' conveniently
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=42)

    # Split into Train (Known, mid_count > 0) and Prediction (Unknown, mid_count == 0)
    train_df = full_df[full_df['mid_count'] > 0].reset_index(drop=True)
    pred_df_full = full_df[full_df['mid_count'] == 0].reset_index(drop=True)

    # 2. Identify Target Rows (Unknowns with Known Reverse Flow)
    # We enrich the prediction set with reverse flows looked up from the TRAINING set.
    # mask_prob=0.0 means we get the natural availability (no artificial masking).
    pred_df_enriched = add_reverse_flow_feature(pred_df_full, train_df, mask_prob=0.0)

    # Filter for rows where reverse flow is explicitly known (> 0)
    # Note: 'reverse_flow' is 0 if not found.
    target_df = pred_df_enriched[pred_df_enriched['reverse_flow'] > 0].reset_index(drop=True)

    print(f"  Total missing entries (zeros) in matrix: {len(pred_df_full)}")
    print(f"  Entries with KNOWN reverse flow data:    {len(target_df)}")

    if len(target_df) == 0:
        print("  No entries found with known reverse flow. Exiting.")
        return None

    # 3. Train Models
    # We train on the FULL available dataset (train_df).
    # We must also enrich the training set with its own reverse flows so the model learns to use this feature.
    print("\nTraining models on full known dataset...")
    train_df_enriched = add_reverse_flow_feature(train_df, train_df, mask_prob=0.0)

    # Use 'log' weight strategy as standard for these models in this project
    weight_strategy = 'log'

    # A. XGBoost
    print("  Training XGBoost...")
    xgb_model_instance = xgboost_model.fit(train_df_enriched, weight_strategy=weight_strategy)
    xgb_preds = xgboost_model.predict(xgb_model_instance, target_df)

    # B. Random Forest
    print("  Training Random Forest...")
    rf_model_instance = random_forest_model.fit(train_df_enriched, weight_strategy=weight_strategy)
    rf_preds = random_forest_model.predict(rf_model_instance, target_df)

    # 4. Ensemble Prediction (50/50 Average)
    print("\nCalculating 50/50 Ensemble Predictions...")
    ensemble_preds = (xgb_preds + rf_preds) / 2

    # 5. Output Results
    target_df['predicted_flow_ensemble'] = ensemble_preds
    target_df['xgb_pred'] = xgb_preds
    target_df['rf_pred'] = rf_preds

    # Select columns to save
    output_cols = [
        'origin_city', 'destination_city', 'distance_km',
        'reverse_flow',
        'xgb_pred', 'rf_pred', 'predicted_flow_ensemble'
    ]

    print("\nSample Predictions:")
    print(target_df[output_cols].head())

    output_dir = RESULTS
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'reverse_flow_imputed_50_50.csv'

    target_df[output_cols].to_csv(output_path, index=False)
    print(f"\nSaved {len(target_df)} predictions to: {output_path}")

    return target_df

# ------------------------------------------------------------------------
def run_ensemble_reverse_flow_experiment():
    """
    Experiment: Test the combined R^2 score of a 50/50 weighted average of
    Random Forest and XGBoost on 100% reverse flow validation sets.
    """
    from sklearn.model_selection import RepeatedKFold

    print("=" * 80)
    print("EXPERIMENT: 50/50 ENSEMBLE (RF + XGB) on 100% REVERSE FLOW VALIDATION SUBSET")
    print("=" * 80)

    # 1. Load Data
    _, _, full_df = splitter.prepare_splits(train_size=1.0, random_state=42)

    # Filter to only known data for training/validation (Ground truth exists)
    known_data = full_df[full_df['mid_count'] > 0].reset_index(drop=True)

    # 2. Setup Cross-Validation
    n_splits = 10
    n_repeats = 5
    kf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)

    print(f"Starting {n_repeats}x Repeated {n_splits}-Fold Cross-Validation...")

    xgb_scores = []
    rf_scores = []
    ensemble_scores = []

    # Helper for scoring
    def calc_log_r2_local(y_t, y_p):
        EPS = 1e-6
        log_t = np.log(y_t + EPS)
        log_p = np.log(np.maximum(y_p, EPS))
        ss_res = np.sum((log_t - log_p) ** 2)
        ss_tot = np.sum((log_t - np.mean(log_t)) ** 2)
        return 1 - (ss_res / ss_tot)

    total_folds = n_splits * n_repeats

    for i, (train_idx, val_idx) in enumerate(kf.split(known_data)):
        print(f"  Processing Fold {i+1}/{total_folds}...", end='\r')

        train_fold = known_data.iloc[train_idx].reset_index(drop=True)
        val_fold = known_data.iloc[val_idx].reset_index(drop=True)

        # Enrich Data
        # Train: Use Natural Availability (or mask_prob=0.0)
        train_fold_enriched = add_reverse_flow_feature(train_fold, train_fold, mask_prob=0.0)

        # Validation: Use Natural Availability and then filter
        val_fold_enriched = add_reverse_flow_feature(val_fold, train_fold, mask_prob=0.0)

        # Keep only rows with a known reverse flow (the "100% reverse flow" condition)
        val_fold_ideal = val_fold_enriched[val_fold_enriched['reverse_flow'] > 0].reset_index(drop=True)

        if len(val_fold_ideal) == 0:
            continue

        xgb_model_inst = xgboost_model.fit(train_fold_enriched, weight_strategy='log')
        xgb_preds = xgboost_model.predict(xgb_model_inst, val_fold_ideal)

        rf_model_inst = random_forest_model.fit(train_fold_enriched, weight_strategy='log')
        rf_preds = random_forest_model.predict(rf_model_inst, val_fold_ideal)

        # Ensemble 50/50
        ensemble_preds = (xgb_preds + rf_preds) / 2

        y_true = val_fold_ideal['weighted_sum'].values

        xgb_scores.append(calc_log_r2_local(y_true, xgb_preds))
        rf_scores.append(calc_log_r2_local(y_true, rf_preds))
        ensemble_scores.append(calc_log_r2_local(y_true, ensemble_preds))

    print(f"\nCompleted {len(ensemble_scores)} folds.")

    mean_xgb = np.mean(xgb_scores)
    mean_rf = np.mean(rf_scores)
    mean_ens = np.mean(ensemble_scores)

    print("\n" + "="*60)
    print("RESULTS (Average Log-R² on Ideal Subset)")
    print("="*60)
    print(f"  XGBoost:         {mean_xgb:.4f}")
    print(f"  Random Forest:   {mean_rf:.4f}")
    print(f"  50/50 Ensemble:  {mean_ens:.4f}  <-- Target Metric")
    print("="*60)

    return ensemble_scores

# ------------------------------------------------------------------------
EXPERIMENTS = {
    'ensemble': run_ensemble_optimization_experiment,
    'train_size': run_train_size_experiments,
    'data_availability': run_data_availability_experiments,
    'combined': run_combined_experiments,
    'correlation': run_prediction_correlation_experiment,
    'reverse_flow': run_reverse_flow_experiment,
    'reverse_predict': predict_missing_with_reverse_flow,
    'reverse_ensemble': run_ensemble_reverse_flow_experiment,
}


def main():
    """Run one experiment; see `python main_extended.py --help`."""
    import argparse
    ap = argparse.ArgumentParser(
        description="Experiment orchestrator. 'ensemble' is the cross-validation "
                    "and weight optimisation behind the published matrix "
                    "(writes final_imputed_matrix.csv); 'combined' is the "
                    "sensitivity sweep behind the heatmaps (writes "
                    "detailed_results.csv); the others are the auxiliary "
                    "experiments of the article.")
    ap.add_argument('--experiment', choices=sorted(EXPERIMENTS), default='ensemble')
    args = ap.parse_args()

    print("=" * 80)
    print(f"MAIN EXTENDED - EXPERIMENT: {args.experiment}")
    print("=" * 80)

    result = EXPERIMENTS[args.experiment]()

    # The sweep experiments return one record per run; the visualizer turns
    # them into detailed_results.csv and the sensitivity figures.
    if isinstance(result, list) and result and isinstance(result[0], dict) \
            and 'r_squared' in result[0]:
        print("\n" + "=" * 80)
        print("GENERATING COMPARISON RESULTS...")
        print("=" * 80)
        results_visualizer.generate_report(result)

    print("\nDONE")


if __name__ == '__main__':
    main()
