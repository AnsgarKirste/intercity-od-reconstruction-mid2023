"""
Gravity Model Basic - Classic gravity model with only population and distance

This module provides the simplest gravity model formulation:
    Flow = k * (Pop_origin^alpha) * (Pop_dest^beta) / (Distance^gamma)

Or in log form:
    log(Flow) = k + alpha*log(Pop_o) + beta*log(Pop_d) - gamma*log(Dist)

This is the baseline model for comparison with extended models.
"""

import numpy as np
import pandas as pd

from gravity_utils import (
    calculate_metrics,
    calculate_sample_weights,
    EPSILON
)


def prepare_features_basic(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for basic gravity model.

    Model: log(Flow) = k + alpha*log(Pop_o) + beta*log(Pop_d) - gamma*log(Dist)

    Args:
        df: DataFrame with all features merged

    Returns:
        Tuple of (X, y, feature_names)
    """
    # Log-transformed features (core gravity model only)
    log_pop_origin = np.log(df['population_origin'].values + EPSILON)
    log_pop_dest = np.log(df['population_dest'].values + EPSILON)
    log_distance = np.log(df['distance_km'].values + EPSILON)

    # Target variable (log-transformed flow)
    log_flow = np.log(df['weighted_sum'].values + EPSILON)

    # Build feature matrix (only intercept, population, and distance)
    n_samples = len(df)
    X = np.column_stack([
        np.ones(n_samples),      # Intercept
        log_pop_origin,          # Origin population
        log_pop_dest,            # Destination population
        log_distance             # Distance
    ])

    y = log_flow

    feature_names = [
        'intercept',
        'log_pop_origin',
        'log_pop_dest',
        'log_distance'
    ]

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Fit basic gravity model using weighted least squares.

    Args:
        train_df: Training data with all features
        weight_strategy: Weighting strategy ('none', 'linear', 'sqrt', 'log')

    Returns:
        Dictionary containing:
        - coefficients: numpy array of fitted coefficients
        - feature_names: list of feature names corresponding to coefficients
        - weight_strategy: the weighting strategy used
    """
    X, y, feature_names = prepare_features_basic(train_df)

    weights = calculate_sample_weights(train_df['mid_count'].values, weight_strategy)

    # Weighted least squares: beta = (X'WX)^-1 X'Wy
    # where W is diagonal matrix of weights
    W = np.diag(weights)
    XtWX = X.T @ W @ X
    XtWy = X.T @ W @ y
    coefficients = np.linalg.lstsq(XtWX, XtWy, rcond=None)[0]

    return {
        'coefficients': coefficients,
        'feature_names': feature_names,
        'weight_strategy': weight_strategy
    }


def evaluate(model: dict, val_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Evaluate fitted model on validation data.

    Args:
        model: Dictionary from fit() containing coefficients and feature_names
        val_df: Validation data with all features
        weight_strategy: Weighting strategy (for consistency tracking)

    Returns:
        Dictionary with evaluation metrics
    """
    X, y_true_log, _ = prepare_features_basic(val_df)

    # Make predictions (in log space)
    y_pred_log = X @ model['coefficients']

    # Convert to original scale
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)

    # Calculate metrics (unweighted, as we're evaluating prediction accuracy)
    metrics = calculate_metrics(y_true, y_pred)

    result = {
        'r_squared': metrics['R2_log'],  # R² in log space (standard for gravity)
        'rmse': metrics['RMSE_log'],
        'n_samples': len(val_df),
        'coefficients': model['coefficients'],
        'feature_names': model['feature_names']
    }

    return result


def predict(model: dict, df: pd.DataFrame) -> np.ndarray:
    """
    Generate predictions for a given DataFrame using the fitted coefficients.

    Args:
        model: Dictionary from fit() containing coefficients
        df: DataFrame with all features

    Returns:
        Array of predictions (in original scale, not log)
    """
    X, _, _ = prepare_features_basic(df)

    # Make predictions (in log space)
    y_pred_log = X @ model['coefficients']

    # Convert to original scale
    y_pred = np.exp(y_pred_log)

    return y_pred

