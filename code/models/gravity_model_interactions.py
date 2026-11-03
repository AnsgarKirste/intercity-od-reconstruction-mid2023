"""
Gravity Model with Interactions - Gravity model with extended features and multiplicative interactions

This module extends the basic gravity model with interaction terms that may capture
non-linear relationships between features. This model is more prone to overfitting.

Includes 6 interaction terms:
1. log(Pop_origin) × log(Pop_dest) × log(Distance) - Three-way core gravity interaction
2. log(Pop_origin) × log(Pop_dest) - Population interaction
3. quali_opnv_origin × quali_opnv_dest - Public transport quality matching
4. quali_nv_origin × quali_nv_dest - Local transport quality matching
5. tourism_origin × tourism_dest - Tourism matching
6. wohnlage_origin × wohnlage_dest - Residential quality matching
"""

import numpy as np
import pandas as pd

from gravity_utils import (
    calculate_metrics,
    calculate_sample_weights,
    EPSILON
)


def prepare_features_with_interactions(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for gravity model with interactions.

    Model: log(Flow) = k + alpha*log(Pop_o) + beta*log(Pop_d) - gamma*log(Dist) +
                       theta1*tourism_o + theta2*tourism_d +
                       theta3*quali_nv_o + theta4*quali_nv_d +
                       theta5*wohnlage_o + theta6*wohnlage_d +
                       theta7*quali_opnv_o + theta8*quali_opnv_d +
                       [INTERACTION TERMS]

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

    # Log-transformed features (core gravity model)
    log_pop_origin = np.log(df['population_origin'].values + EPSILON)
    log_pop_dest = np.log(df['population_dest'].values + EPSILON)
    log_distance = np.log(df['distance_km'].values + EPSILON)

    # Extended features (already in appropriate scale, not log-transformed)
    tourism_origin = df['tourism_origin'].apply(parse_tourism).values
    tourism_dest = df['tourism_dest'].apply(parse_tourism).values
    quali_nv_origin = df['quali_nv_origin'].fillna(0).values
    quali_nv_dest = df['quali_nv_dest'].fillna(0).values
    wohnlage_origin = df['wohnlage_origin'].fillna(0).values
    wohnlage_dest = df['wohnlage_dest'].fillna(0).values
    quali_opnv_origin = df['quali_opnv_origin'].fillna(0).values
    quali_opnv_dest = df['quali_opnv_dest'].fillna(0).values

    # Target variable (log-transformed average weight per trip)
    # weighted_sum or average_weight
    log_flow = np.log(df['weighted_sum'].values + EPSILON)

    interaction_pop_pop_dist = log_pop_origin * log_pop_dest * log_distance  # Three-way interaction
    interaction_pop_pop = log_pop_origin * log_pop_dest  # Population interaction
    interaction_opnv_opnv = quali_opnv_origin * quali_opnv_dest  # Public transport matching
    interaction_nv_nv = quali_nv_origin * quali_nv_dest  # Local transport matching
    interaction_tourism_tourism = tourism_origin * tourism_dest  # Tourism matching
    interaction_wohnlage_wohnlage = wohnlage_origin * wohnlage_dest  # Residential quality matching

    n_samples = len(df)
    X = np.column_stack([
        np.ones(n_samples),      # Intercept
        log_pop_origin,          # Core gravity: origin population
        log_pop_dest,            # Core gravity: destination population
        log_distance,            # Core gravity: distance
        tourism_origin,          # Extended: origin tourism
        tourism_dest,            # Extended: destination tourism
        quali_nv_origin,         # Extended: origin local transport quality
        quali_nv_dest,           # Extended: destination local transport quality
        wohnlage_origin,         # Extended: origin residential quality
        wohnlage_dest,           # Extended: destination residential quality
        quali_opnv_origin,       # Extended: origin public transport quality
        quali_opnv_dest,         # Extended: destination public transport quality
        interaction_pop_pop_dist,      # Interaction: Pop_o × Pop_d × Dist
        interaction_pop_pop,           # Interaction: Pop_o × Pop_d
        interaction_opnv_opnv,         # Interaction: OPNV_o × OPNV_d
        interaction_nv_nv,             # Interaction: NV_o × NV_d
        interaction_tourism_tourism,   # Interaction: Tourism_o × Tourism_d
        interaction_wohnlage_wohnlage  # Interaction: Wohnlage_o × Wohnlage_d
    ])

    y = log_flow

    feature_names = [
        'intercept',
        'log_pop_origin',
        'log_pop_dest',
        'log_distance',
        'tourism_origin',
        'tourism_dest',
        'quali_nv_origin',
        'quali_nv_dest',
        'wohnlage_origin',
        'wohnlage_dest',
        'quali_opnv_origin',
        'quali_opnv_dest',
        'log_pop_o×log_pop_d×log_dist',  # Interaction term
        'log_pop_o×log_pop_d',            # Interaction term
        'opnv_o×opnv_d',                  # Interaction term
        'nv_o×nv_d',                      # Interaction term
        'tourism_o×tourism_d',            # Interaction term
        'wohnlage_o×wohnlage_d'           # Interaction term
    ]

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Fit gravity model with interactions using weighted least squares.

    Args:
        train_df: Training data with all features
        weight_strategy: Weighting strategy ('none', 'linear', 'sqrt', 'log')

    Returns:
        Dictionary containing:
        - coefficients: numpy array of fitted coefficients
        - feature_names: list of feature names corresponding to coefficients
        - weight_strategy: the weighting strategy used
    """
    X, y, feature_names = prepare_features_with_interactions(train_df)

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
    X, y_true_log, _ = prepare_features_with_interactions(val_df)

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
    X, _, _ = prepare_features_with_interactions(df)

    # Make predictions (in log space)
    y_pred_log = X @ model['coefficients']

    # Convert to original scale
    y_pred = np.exp(y_pred_log)

    return y_pred
