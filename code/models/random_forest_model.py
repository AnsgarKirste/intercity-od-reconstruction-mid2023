"""
Random Forest Model - Ensemble of Decision Trees for travel prediction

This module uses Random Forest Regression to predict travel flows.
Random Forest is a non-parametric ensemble method that can capture non-linear
relationships and interactions between features automatically.
"""

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise ImportError("scikit-learn not installed. Run: pip install scikit-learn")

from gravity_utils import (
    calculate_metrics,
    calculate_sample_weights,
    EPSILON
)


def prepare_features_rf(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for Random Forest model.

    Args:
        df: DataFrame with all features merged

    Returns:
        Tuple of (X, y, feature_names)
    """
    # Helper function to parse tourism string (e.g., "1,2,3" -> mean value)
    def parse_tourism(tourism_str):
        if pd.isna(tourism_str) or tourism_str == '':
            return 0.0
        # Parse comma-separated values and take mean
        values = [float(x) for x in str(tourism_str).split(',')]
        return np.mean(values)

    # Extract raw features (RF handles non-linearities, but log is fine too)
    # Using raw features to let RF find the splits
    population_origin = df['population_origin'].values
    population_dest = df['population_dest'].values
    distance = df['distance_km'].values

    # Extended features
    tourism_origin = df['tourism_origin'].apply(parse_tourism).values
    tourism_dest = df['tourism_dest'].apply(parse_tourism).values
    quali_nv_origin = df['quali_nv_origin'].fillna(0).values
    quali_nv_dest = df['quali_nv_dest'].fillna(0).values
    wohnlage_origin = df['wohnlage_origin'].fillna(0).values
    wohnlage_dest = df['wohnlage_dest'].fillna(0).values
    quali_opnv_origin = df['quali_opnv_origin'].fillna(0).values
    quali_opnv_dest = df['quali_opnv_dest'].fillna(0).values

    # Target variable - Log transformed for simpler MSE minimization
    # Standard MSE on raw counts is dominated by large values.
    # Logic: Gravity models are usually log-linear.
    target = np.log(df['weighted_sum'].values + EPSILON)

    cols_to_stack = [
        population_origin,
        population_dest,
        distance,
        tourism_origin,
        tourism_dest,
        quali_nv_origin,
        quali_nv_dest,
        wohnlage_origin,
        wohnlage_dest,
        quali_opnv_origin,
        quali_opnv_dest
    ]

    feature_names = [
        'population_origin',
        'population_dest',
        'distance_km',
        'tourism_origin',
        'tourism_dest',
        'quali_nv_origin',
        'quali_nv_dest',
        'wohnlage_origin',
        'wohnlage_dest',
        'quali_opnv_origin',
        'quali_opnv_dest'
    ]

    if 'reverse_flow' in df.columns:
        reverse_flow = df['reverse_flow'].fillna(0).values
        # Log transform reverse flow
        log_reverse_flow = np.log(reverse_flow + EPSILON)
        cols_to_stack.append(log_reverse_flow)
        feature_names.append('log_reverse_flow')

    X = np.column_stack(cols_to_stack)

    y = target

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none', random_state: int = 42) -> dict:
    """
    Fit Random Forest model with optional sample weighting.

    Args:
        train_df: Training data with all features
        weight_strategy: Strategy to calculate sample weights
        random_state: Random seed for reproducibility

    Returns:
        Dictionary containing:
        - model: trained RandomForestRegressor model
        - scaler: fitted StandardScaler for features
        - feature_names: list of feature names
    """
    X, y, feature_names = prepare_features_rf(train_df)

    # RandomForestRegressor supports sample_weight in fit()
    sample_weights = None
    if weight_strategy != 'none':
        if 'mid_count' in train_df.columns:
            sample_weights = calculate_sample_weights(train_df['mid_count'].values, weight_strategy)
        else:
            print(f"Warning: 'mid_count' column not found for weighting strategy '{weight_strategy}'. Using equal weights.")
            sample_weights = np.ones(len(train_df))

    # Standardize features (Not strictly necessary for RF, but good practice)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf_model = RandomForestRegressor(
        n_estimators=100,  # Number of trees
        max_depth=None,    # Allow full depth (can limit if overfitting)
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=random_state, # Use provided seed
        n_jobs=-1          # Use all cores
    )

    rf_model.fit(X_scaled, y, sample_weight=sample_weights)

    return {
        'model': rf_model,
        'scaler': scaler,
        'feature_names': feature_names
    }


def evaluate(model: dict, val_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Evaluate fitted Random Forest model on validation data.

    Args:
        model: Dictionary from fit() containing trained model, scaler, and feature_names
        val_df: Validation data with all features
        weight_strategy: Weighting strategy (for consistency tracking)

    Returns:
        Dictionary with evaluation metrics
    """
    X, y_true_log, _ = prepare_features_rf(val_df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (in log space)
    y_pred_log = model['model'].predict(X_scaled)

    # Convert to original scale
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)

    metrics = calculate_metrics(y_true, y_pred)

    # Package results
    result = {
        'r_squared': metrics['R2_log'],  # R² in log space for comparability
        'rmse': metrics['RMSE_log'],
        'n_samples': len(val_df),
        'feature_names': model['feature_names'],
        'feature_importances': model['model'].feature_importances_.tolist()
    }

    return result


def predict(model: dict, df: pd.DataFrame) -> np.ndarray:
    """
    Generate predictions for a given DataFrame using the trained model.

    Args:
        model: Dictionary from fit() containing trained model and scaler
        df: DataFrame with all features

    Returns:
        Array of predictions (in original scale, not log)
    """
    X, _, _ = prepare_features_rf(df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (in log space)
    y_pred_log = model['model'].predict(X_scaled)

    # Convert to original scale
    y_pred = np.exp(y_pred_log)

    return y_pred

