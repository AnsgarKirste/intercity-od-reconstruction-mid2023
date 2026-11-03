"""
Data Splitter Extended - Modular splitting for extended gravity model features

This script provides reusable functions to:
1. Load city features and OD pairs from CSV
2. Merge origin and destination city features onto each OD pair
3. Split data into training and validation sets with configurable parameters
4. Return DataFrames ready for any modeling approach

Design: Returns DataFrames (not saves files) for flexibility in experimentation.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import DATA, MID_DIR, add_modules_to_path, require_mid
add_modules_to_path()

import pandas as pd
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=1)
def load_data(base_dir: Path) -> tuple:
    """
    Load city features and OD pairs from CSV files.

    Args:
        base_dir: unused, kept for call compatibility; inputs come from paths.py

    Returns:
        Tuple of (city_features_df, od_pairs_df)
    """
    # city_features.csv is part of this repository, od_pairs.csv is not:
    # it holds the exact survey counts and is restricted (see paths.py).
    require_mid('od_pairs.csv')
    city_features = pd.read_csv(DATA / 'city_features.csv')
    od_pairs = pd.read_csv(MID_DIR / 'od_pairs.csv')

    return city_features, od_pairs


def merge_features(od_pairs: pd.DataFrame, city_features: pd.DataFrame) -> pd.DataFrame:
    """
    Merge origin and destination city features onto each OD pair.

    For each OD pair, adds:
    - Origin city features (population, tourism, transport quality, etc.)
    - Destination city features (same features)

    Args:
        od_pairs: DataFrame with origin_city, destination_city, distance_km, etc.
        city_features: DataFrame with city-level features

    Returns:
        DataFrame with all origin and destination features merged
    """
    # Merge origin city features (suffix: _origin)
    merged = od_pairs.merge(
        city_features,
        left_on='origin_city',
        right_on='city',
        how='left',
        suffixes=('', '_origin')
    )

    # Drop redundant columns from origin merge
    merged = merged.drop(columns=['city', 'kkz', 'lat', 'lon'])

    # Rename origin feature columns
    origin_feature_cols = ['population', 'tourism', 'quali_nv', 'wohnlage', 'quali_opnv']
    for col in origin_feature_cols:
        if col in merged.columns:
            merged = merged.rename(columns={col: f'{col}_origin'})

    # Merge destination city features (suffix: _dest)
    merged = merged.merge(
        city_features,
        left_on='destination_city',
        right_on='city',
        how='left',
        suffixes=('', '_dest')
    )

    # Drop redundant columns from destination merge
    merged = merged.drop(columns=['city', 'kkz', 'lat', 'lon'])

    # Rename destination feature columns
    dest_feature_cols = ['population', 'tourism', 'quali_nv', 'wohnlage', 'quali_opnv']
    for col in dest_feature_cols:
        if col in merged.columns:
            merged = merged.rename(columns={col: f'{col}_dest'})

    return merged


def split_data(merged_df: pd.DataFrame,
               train_size: float = 0.8,
               random_state: int = 42,
               split_on_nonzero_only: bool = True) -> tuple:
    """
    Split merged OD pairs into training and validation sets.

    Args:
        merged_df: DataFrame with all features merged
        train_size: Fraction of data for training (e.g., 0.8 for 80/20, 0.5 for 50/50)
        random_state: Random seed for reproducibility
        split_on_nonzero_only: If True, only split pairs with mid_count > 0
                               If False, split all pairs

    Returns:
        Tuple of (train_df, val_df)
    """
    # Optionally filter to non-zero pairs only
    if split_on_nonzero_only:
        data_to_split = merged_df[merged_df['mid_count'] > 0].copy()
    else:
        data_to_split = merged_df.copy()

    # Random split
    np.random.seed(random_state)
    n_samples = len(data_to_split)
    indices = np.random.permutation(n_samples)

    split_idx = int(n_samples * train_size)

    # Split into train and validation
    train_indices = indices[:split_idx]
    val_indices = indices[split_idx:]

    train_df = data_to_split.iloc[train_indices].reset_index(drop=True)
    val_df = data_to_split.iloc[val_indices].reset_index(drop=True)

    return train_df, val_df


def prepare_splits(train_size: float = 0.8,
                   random_state: int = 42,
                   split_on_nonzero_only: bool = True,
                   data_availability: float = 1.0,
                   base_dir: Path = None) -> tuple:
    """
    Complete pipeline: load data, merge features, optionally subsample, and split.

    This is the main function to call from other scripts.

    Args:
        train_size: Fraction of data for training (0.0 to 1.0)
        random_state: Random seed for reproducibility
        split_on_nonzero_only: If True, only split pairs with data
        data_availability: Fraction of total data to use (0.0 to 1.0).
                          Use this to simulate having less data available.
                          E.g., 0.5 means use only 50% of the full dataset.
        base_dir: Base directory (if None, uses script parent directory)

    Returns:
        Tuple of (train_df, val_df, full_merged_df)
        - train_df: Training set with all features
        - val_df: Validation set with all features
        - full_merged_df: Complete merged dataset (for reference)
    """
    if base_dir is None:
        base_dir = Path(__file__).parent.parent

    # Step 1: Load data
    city_features, od_pairs = load_data(base_dir)

    # Step 2: Merge features
    merged_df = merge_features(od_pairs, city_features)

    # Step 2.5: Subsample data if data_availability < 1.0
    if data_availability < 1.0:
        if split_on_nonzero_only:
            available_df = merged_df[merged_df['mid_count'] > 0].copy()
        else:
            available_df = merged_df.copy()

        # Subsample
        np.random.seed(random_state)
        n_total = len(available_df)
        n_subset = int(n_total * data_availability)
        subset_indices = np.random.choice(n_total, n_subset, replace=False)
        subsampled_df = available_df.iloc[subset_indices].reset_index(drop=True)

        # Now split the subsampled data
        train_df, val_df = split_data(
            subsampled_df,
            train_size=train_size,
            random_state=random_state + 1,  # Different seed for split
            split_on_nonzero_only=False  # Already filtered
        )
    else:
        # Original behavior: split the full dataset
        train_df, val_df = split_data(
            merged_df,
            train_size=train_size,
            random_state=random_state,
            split_on_nonzero_only=split_on_nonzero_only
        )

    return train_df, val_df, merged_df


def generate_repeated_kfold_splits(data: pd.DataFrame,
                                   n_splits: int = 10,
                                   n_repeats: int = 5,
                                   random_state: int = 42) -> list:
    """
    Generates indices for Repeated K-Fold Cross-Validation.

    This ensures that every data point is used for validation exactly 'n_repeats' times,
    providing a robust dataset for optimizing ensemble weights.

    Args:
        data: The dataframe containing the training data.
        n_splits: Number of folds (K). 10 is recommended.
        n_repeats: Number of times to repeat the K-Fold process.
        random_state: Seed for reproducibility.

    Returns:
        List of tuples: [(train_indices, val_indices), ...]
    """
    from sklearn.model_selection import RepeatedKFold

    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)

    splits = list(rkf.split(data))

    return splits

# =============================================================================
# OPTIONAL: Standalone execution for testing
# =============================================================================

def main():
    """Test the splitting pipeline and print summary statistics."""
    print("=" * 60)
    print("DATA SPLITTER EXTENDED - TEST RUN")
    print("=" * 60)

    # Test with 80/20 split
    print("\nTesting 80/20 split...")
    train_df, val_df, full_df = prepare_splits(train_size=0.8, random_state=42)

    print(f"\nFull dataset: {len(full_df)} OD pairs")
    print(f"  Pairs with data (mid_count > 0): {(full_df['mid_count'] > 0).sum()}")
    print(f"  Pairs without data: {(full_df['mid_count'] == 0).sum()}")

    print(f"\nTraining set: {len(train_df)} pairs")
    print(f"Validation set: {len(val_df)} pairs")

    print(f"\nFeature columns in merged data:")
    print(f"  {list(train_df.columns)}")

    print(f"\nSample row from training set:")
    print(train_df.iloc[0])

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
