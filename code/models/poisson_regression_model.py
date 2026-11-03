"""
Poisson Regression Model - GLM with Poisson distribution for travel prediction

This module uses Poisson Regression to predict travel flows.
Poisson regression is naturally suited for count data (like numbers of trips).
"""

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import PoissonRegressor
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise ImportError("scikit-learn not installed. Run: pip install scikit-learn")

from gravity_utils import (
    calculate_metrics,
    calculate_sample_weights,
    EPSILON
)


def prepare_features_poisson(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for Poisson Regression model.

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

    # Log-transform core gravity variables to match Power Law with Poisson Log-Link
    # y ~ exp(log(Pop)*b1 + log(Dist)*b2)  <==>  y ~ Pop^b1 * Dist^b2
    population_origin = np.log(df['population_origin'].values + EPSILON)
    population_dest = np.log(df['population_dest'].values + EPSILON)
    distance = np.log(df['distance_km'].values + EPSILON)

    # Extended features
    tourism_origin = df['tourism_origin'].apply(parse_tourism).values
    tourism_dest = df['tourism_dest'].apply(parse_tourism).values
    quali_nv_origin = df['quali_nv_origin'].fillna(0).values
    quali_nv_dest = df['quali_nv_dest'].fillna(0).values
    wohnlage_origin = df['wohnlage_origin'].fillna(0).values
    wohnlage_dest = df['wohnlage_dest'].fillna(0).values
    quali_opnv_origin = df['quali_opnv_origin'].fillna(0).values
    quali_opnv_dest = df['quali_opnv_dest'].fillna(0).values

    # Target variable - RAW COUNTS for Poisson (not log transformed)
    target = df['weighted_sum'].values

    X = np.column_stack([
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
    ])

    y = target

    feature_names = [
        'log_population_origin',
        'log_population_dest',
        'log_distance_km',
        'tourism_origin',
        'tourism_dest',
        'quali_nv_origin',
        'quali_nv_dest',
        'wohnlage_origin',
        'wohnlage_dest',
        'quali_opnv_origin',
        'quali_opnv_dest'
    ]

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Fit Poisson Regression model with optional sample weighting.

    Args:
        train_df: Training data with all features
        weight_strategy: Strategy to calculate sample weights

    Returns:
        Dictionary containing:
        - model: trained PoissonRegressor model
        - scaler: fitted StandardScaler for features
        - feature_names: list of feature names
    """
    X, y, feature_names = prepare_features_poisson(train_df)

    # PoissonRegressor supports sample_weight in fit()
    sample_weights = None
    if weight_strategy != 'none':
        # Default to ones if mid_count is missing (shouldn't happen in this pipeline)
        if 'mid_count' in train_df.columns:
            sample_weights = calculate_sample_weights(train_df['mid_count'].values, weight_strategy)
        else:
            print(f"Warning: 'mid_count' column not found for weighting strategy '{weight_strategy}'. Using equal weights.")
            sample_weights = np.ones(len(train_df))

    # Standardize features (Important for Regularization in PoissonRegressor)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # alpha=0.01 adds a small amount of L2 regularization to prevent overfitting
    # solver='lbfgs' is robust
    poisson_model = PoissonRegressor(
        alpha=0.01,
        max_iter=1000,
        solver='lbfgs',
        verbose=0
    )

    poisson_model.fit(X_scaled, y, sample_weight=sample_weights)

    return {
        'model': poisson_model,
        'scaler': scaler,
        'feature_names': feature_names
    }


def evaluate(model: dict, val_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Evaluate fitted Poisson model on validation data.

    Args:
        model: Dictionary from fit() containing trained model, scaler, and feature_names
        val_df: Validation data with all features
        weight_strategy: Weighting strategy (for consistency tracking)

    Returns:
        Dictionary with evaluation metrics
    """
    X, y_true, _ = prepare_features_poisson(val_df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (PoissonRegressor predicts expected counts directly)
    y_pred = model['model'].predict(X_scaled)

    # Ensure non-negative predictions (Poisson should naturally do this, but safe to clamp)
    y_pred = np.maximum(y_pred, 0)

    metrics = calculate_metrics(y_true, y_pred)

    # Package results
    result = {
        'r_squared': metrics['R2_log'],  # R² in log space for comparability
        'rmse': metrics['RMSE_log'],
        'n_samples': len(val_df),
        'feature_names': model['feature_names'],
        'model_params': {
            'intercept': model['model'].intercept_,
            'coef': model['model'].coef_.tolist()
        }
    }

    return result


def predict(model: dict, df: pd.DataFrame) -> np.ndarray:
    """
    Generate predictions for a given DataFrame using the fitted model.

    Args:
        model: Dictionary from fit() containing model and scaler
        df: DataFrame with all features

    Returns:
        Array of predictions (counts)
    """
    X, _, _ = prepare_features_poisson(df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (PoissonRegressor predicts expected counts directly)
    y_pred = model['model'].predict(X_scaled)

    # Ensure non-negative predictions
    y_pred = np.maximum(y_pred, 0)

    return y_pred

