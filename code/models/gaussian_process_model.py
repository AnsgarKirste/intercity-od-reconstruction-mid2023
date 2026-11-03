"""
Gaussian Process Model - GP regression for travel prediction

This module uses Gaussian Process Regression (GPR) to predict travel flows.
GPR is a non-parametric Bayesian approach that provides uncertainty estimates.
"""

import numpy as np
import pandas as pd

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise ImportError("scikit-learn not installed. Run: pip install scikit-learn")

from gravity_utils import (
    calculate_metrics,
    EPSILON
)


def prepare_features_gp(df: pd.DataFrame) -> tuple:
    """
    Prepare feature matrix X and target y for Gaussian Process model.

    GP works best with standardized features, so we include a scaler.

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

    # Extract raw features (will be standardized later)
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

    # Target variable (LOG-TRANSFORMED for consistency with gravity models)
    target = np.log(df['weighted_sum'].values + EPSILON)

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

    return X, y, feature_names


def fit(train_df: pd.DataFrame, weight_strategy: str = 'none', random_state: int = 42) -> dict:
    """
    Fit Gaussian Process model.
    Note: Sample weighting is currently NOT supported for GP, so weight_strategy is ignored.

    Args:
        train_df: Training data with all features
        weight_strategy: Weighting strategy (ignored for GP)
        random_state: Random seed for optimizer

    Returns:
        Dictionary containing:
        - model: trained GP model
        - scaler: fitted StandardScaler for features
        - feature_names: list of feature names
    """
    if weight_strategy != 'none':
        print(f"Warning: Gaussian Process model currently does not support sample weighting. Strategy '{weight_strategy}' will be ignored.")

    X, y, feature_names = prepare_features_gp(train_df)

    # Standardize features (Critical for GP to measure distance correctly)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Define kernel: Matern (structure) + White noise (observation error)
    # We allow the noise level to go lower (1e-6) to avoid the warning you saw previously,
    # but strictly positive to prevent overfitting to a singularity.
    kernel = (
        ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=2.5) +
        WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-6, 1e1))
    )

    gp_model = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,  # Runs optimization 5 times to avoid local minima
        random_state=random_state, # Use provided seed
        normalize_y=True,        # Helps if target values are large
        alpha=1e-10              # Minimal jitter for numerical stability
    )

    # No downsampling or duplication needed for 1600 rows
    gp_model.fit(X_scaled, y)

    return {
        'model': gp_model,
        'scaler': scaler,
        'feature_names': feature_names
    }


def evaluate(model: dict, val_df: pd.DataFrame, weight_strategy: str = 'none') -> dict:
    """
    Evaluate fitted Gaussian Process model on validation data.

    Args:
        model: Dictionary from fit() containing trained model, scaler, and feature_names
        val_df: Validation data with all features
        weight_strategy: Weighting strategy (for consistency tracking)

    Returns:
        Dictionary with evaluation metrics
    """
    X, y_true_log, _ = prepare_features_gp(val_df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (in log scale, since we trained on log targets)
    # GP also provides uncertainty estimates
    y_pred_log, y_pred_std = model['model'].predict(X_scaled, return_std=True)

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
        'feature_names': model['feature_names'],
        'mean_pred_uncertainty': np.mean(y_pred_std)  # Average prediction uncertainty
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
    X, _, _ = prepare_features_gp(df)

    # Scale features using the fitted scaler
    X_scaled = model['scaler'].transform(X)

    # Make predictions (in log scale)
    y_pred_log = model['model'].predict(X_scaled)

    # Convert to original scale
    y_pred = np.exp(y_pred_log)

    return y_pred

