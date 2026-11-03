"""
Gravity Model Utilities - metrics and sample weights shared by all model modules.
"""

import numpy as np

EPSILON = 1e-6


def calculate_r2_log(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate R² on log scale (standard for gravity models)."""
    log_true = np.log(y_true + EPSILON)
    log_pred = np.log(y_pred + EPSILON)
    ss_res = np.sum((log_true - log_pred) ** 2)
    ss_tot = np.sum((log_true - np.mean(log_true)) ** 2)
    return 1 - (ss_res / ss_tot)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate full set of evaluation metrics."""
    # Original scale
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    # Log scale
    log_true = np.log(y_true + EPSILON)
    log_pred = np.log(y_pred + EPSILON)
    rmse_log = np.sqrt(np.mean((log_true - log_pred) ** 2))
    r2_log = calculate_r2_log(y_true, y_pred)

    return {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'RMSE_log': rmse_log, 'R2_log': r2_log}


def calculate_sample_weights(mid_count: np.ndarray, strategy: str = 'none') -> np.ndarray:
    """
    Calculate observation weights from mid_count based on weighting strategy.

    The idea: Observations with higher mid_count (more survey responses) should
    receive higher weights in the model fitting, as they represent more reliable
    estimates of travel demand.

    Args:
        mid_count: Array of survey count values for each OD pair
        strategy: Weighting strategy to use:
            - 'none': Equal weights for all observations (standard OLS)
            - 'linear': Weight proportional to mid_count (w = mid_count)
            - 'sqrt': Weight proportional to sqrt(mid_count) (w = sqrt(mid_count))
            - 'log': Weight proportional to log(mid_count + 1) (w = log(mid_count + 1))

    Returns:
        Array of sample weights (same length as mid_count)

    Notes:
        - All weights are normalized to sum to the number of observations,
          ensuring consistent scale across strategies
        - For 'none' strategy, returns array of ones (equal weight)
        - The sqrt and log transformations reduce the impact of very large counts
    """
    mid_count = np.asarray(mid_count)
    n = len(mid_count)

    if strategy == 'none':
        # Equal weights (standard OLS)
        weights = np.ones(n)

    elif strategy == 'linear':
        # Linear weighting: w ∝ mid_count
        weights = mid_count.copy()
        weights = weights / np.sum(weights) * n  # Normalize to sum to n

    elif strategy == 'sqrt':
        # Square root weighting: w ∝ sqrt(mid_count)
        # Less extreme than linear, reduces influence of very high counts
        weights = np.sqrt(mid_count)
        weights = weights / np.sum(weights) * n

    elif strategy == 'log':
        # Logarithmic weighting: w ∝ log(mid_count + 1)
        # Most conservative, strongly dampens high counts
        weights = np.log(mid_count + 1)
        weights = weights / np.sum(weights) * n

    else:
        raise ValueError(f"Unknown weighting strategy: '{strategy}'. "
                        f"Must be one of: 'none', 'linear', 'sqrt', 'log'")

    return weights
