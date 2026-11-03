"""
XGBoost Model - Gradient boosting model for travel prediction

This module uses XGBoost (extreme gradient boosting) to predict travel flows.
XGBoost automatically discovers feature interactions and non-linear relationships.
"""

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except ImportError:
    raise ImportError("XGBoost not installed. Run: pip install xgboost")

from gravity_utils import (
    calculate_metrics,
    calculate_sample_weights,
    EPSILON
)


def prepare_features_xgboost(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for XGBoost model.

    XGBoost handles features differently than gravity models:
    - No need for log transforms on features (XGBoost handles non-linearity internally)
    - The target is log-transformed for consistency with the gravity models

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

    # Extract raw features (no log transform needed for XGBoost)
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

    # Target variable, log-transformed for consistency with the gravity models
    # weighted_sum or average_weight
    target = np.log(df['weighted_sum'].values + EPSILON)

    # Build feature matrix (no intercept needed for tree-based models)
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
        # Log transform reverse flow as it is a flow value like target
        log_reverse_flow = np.log(reverse_flow + EPSILON)
        cols_to_stack.append(log_reverse_flow)
        feature_names.append('log_reverse_flow')

    X = np.column_stack(cols_to_stack)

    y = target

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none', random_state: int = 42) -> dict:
    """
    Fit XGBoost model with sample weighting.

    Args:
        train_df: Training data with all features
        weight_strategy: Weighting strategy ('none', 'linear', 'sqrt', 'log')
        random_state: Random seed for reproducibility

    Returns:
        Dictionary containing:
        - model: trained XGBoost model
        - feature_names: list of feature names
        - weight_strategy: the weighting strategy used
    """
    X, y, feature_names = prepare_features_xgboost(train_df)

    weights = calculate_sample_weights(train_df['mid_count'].values, weight_strategy)

    # Configure XGBoost parameters
    # These are reasonable defaults that balance performance and overfitting
    xgb_model = xgb.XGBRegressor(
        n_estimators=100,        # Number of boosting rounds (trees)
        max_depth=6,             # Maximum tree depth (prevents overfitting)
        learning_rate=0.1,       # Step size shrinkage (lower = more conservative)
        subsample=0.8,           # Fraction of samples for each tree (prevents overfitting)
        colsample_bytree=0.8,    # Fraction of features for each tree (prevents overfitting)
        random_state=random_state, # For reproducibility
        objective='reg:squarederror',  # Regression with squared error
        verbosity=0              # Suppress training output
    )

    xgb_model.fit(X, y, sample_weight=weights)

    return {
        'model': xgb_model,
        'feature_names': feature_names,
        'weight_strategy': weight_strategy
    }


def evaluate(model: dict, val_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Evaluate fitted XGBoost model on validation data.

    Args:
        model: Dictionary from fit() containing trained model and feature_names
        val_df: Validation data with all features
        weight_strategy: Weighting strategy (for consistency tracking)

    Returns:
        Dictionary with evaluation metrics
    """
    X, y_true_log, _ = prepare_features_xgboost(val_df)

    # Make predictions (in log scale, since we trained on log targets)
    y_pred_log = model['model'].predict(X)

    # Convert to original scale for metrics
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)

    # Calculate metrics (unweighted, as we're evaluating prediction accuracy)
    metrics = calculate_metrics(y_true, y_pred)

    # Package results
    result = {
        'r_squared': metrics['R2_log'],  # R² in log space
        'rmse': metrics['RMSE_log'],
        'n_samples': len(val_df),
        'feature_names': model['feature_names']
    }

    return result


def predict(model: dict, df: pd.DataFrame) -> np.ndarray:
    """
    Generate predictions for a given DataFrame using the trained model.

    Args:
        model: Dictionary from fit() containing trained model
        df: DataFrame with all features

    Returns:
        Array of predictions (in original scale, not log)
    """
    X, _, _ = prepare_features_xgboost(df)

    # Make predictions (in log scale)
    y_pred_log = model['model'].predict(X)

    # Convert to original scale
    y_pred = np.exp(y_pred_log)

    return y_pred
