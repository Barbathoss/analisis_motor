"""
Preprocessing Module
Data cleaning, feature engineering, and transformations for RUL prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, List, Optional


# Sensors that typically have zero or near-zero variance in FD001
# These will be dropped during preprocessing
SENSORS_TO_DROP = ['sensor_1', 'sensor_5', 'sensor_6', 'sensor_10', 
                   'sensor_16', 'sensor_18', 'sensor_19']

# Operational settings columns
OP_SETTINGS = ['op_setting_1', 'op_setting_2', 'op_setting_3']


def identify_constant_columns(
    df: pd.DataFrame,
    threshold: float = 1e-6
) -> List[str]:
    """
    Identify columns with constant or near-constant values.
    
    Args:
        df: Input DataFrame
        threshold: Standard deviation threshold below which column is constant
    
    Returns:
        List of column names with constant values
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    constant_cols = [
        col for col in numeric_cols
        if df[col].std() < threshold
    ]
    return constant_cols


def remove_constant_features(
    df: pd.DataFrame,
    columns_to_drop: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Remove constant features from the dataset.
    
    Args:
        df: Input DataFrame
        columns_to_drop: Optional list of columns to drop. 
                        If None, automatically detect constant columns.
    
    Returns:
        DataFrame with constant columns removed
    """
    if columns_to_drop is None:
        columns_to_drop = identify_constant_columns(df)
    
    # Only drop columns that exist in the dataframe
    cols_to_drop = [col for col in columns_to_drop if col in df.columns]
    
    print(f"Removing {len(cols_to_drop)} constant columns: {cols_to_drop}")
    return df.drop(columns=cols_to_drop)


def normalize_features(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    method: str = 'standard',
    exclude_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, object]:
    """
    Normalize features using StandardScaler or MinMaxScaler.
    
    Args:
        train_df: Training DataFrame
        test_df: Optional test DataFrame
        method: 'standard' or 'minmax'
        exclude_cols: Columns to exclude from normalization
    
    Returns:
        Tuple of (normalized_train, normalized_test, scaler)
    """
    if exclude_cols is None:
        exclude_cols = ['unit_id', 'cycle', 'RUL']
    
    # Select columns to normalize
    cols_to_normalize = [
        col for col in train_df.columns 
        if col not in exclude_cols
    ]
    
    # Choose scaler
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    # Fit on training data
    train_normalized = train_df.copy()
    train_normalized[cols_to_normalize] = scaler.fit_transform(
        train_df[cols_to_normalize]
    )
    
    # Transform test data if provided
    test_normalized = None
    if test_df is not None:
        test_normalized = test_df.copy()
        test_normalized[cols_to_normalize] = scaler.transform(
            test_df[cols_to_normalize]
        )
    
    return train_normalized, test_normalized, scaler


def add_rolling_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window_sizes: List[int] = [5, 10, 20]
) -> pd.DataFrame:
    """
    Add rolling statistics features for time series data.
    
    Args:
        df: Input DataFrame (must have unit_id column)
        sensor_cols: List of sensor columns to compute rolling stats
        window_sizes: List of window sizes for rolling calculations
    
    Returns:
        DataFrame with additional rolling features
    """
    df = df.copy()
    
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if 'sensor' in col]
    
    # Group by unit and compute rolling statistics
    for col in sensor_cols:
        for window in window_sizes:
            # Rolling mean
            df[f'{col}_roll_mean_{window}'] = df.groupby('unit_id')[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            
            # Rolling standard deviation
            df[f'{col}_roll_std_{window}'] = df.groupby('unit_id')[col].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )
    
    return df


def add_lag_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    lag_steps: List[int] = [1, 5, 10]
) -> pd.DataFrame:
    """
    Add lag features to capture temporal dependencies.
    
    Args:
        df: Input DataFrame
        sensor_cols: List of sensor columns for lag features
        lag_steps: List of lag step sizes
    
    Returns:
        DataFrame with lag features added
    """
    df = df.copy()
    
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if 'sensor' in col]
    
    for col in sensor_cols:
        for lag in lag_steps:
            df[f'{col}_lag_{lag}'] = df.groupby('unit_id')[col].shift(lag)
    
    # Fill NaN values from lag with original values
    df = df.fillna(method='bfill').fillna(method='ffill')
    
    return df


def add_trend_features(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    window: int = 10
) -> pd.DataFrame:
    """
    Add trend features (slope) to capture degradation patterns.
    
    Args:
        df: Input DataFrame
        sensor_cols: List of sensor columns
        window: Window size for trend calculation
    
    Returns:
        DataFrame with trend features
    """
    df = df.copy()
    
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if 'sensor' in col]
    
    def calc_slope(series):
        """Calculate slope using linear regression."""
        if len(series) < 2:
            return 0
        x = np.arange(len(series))
        slope, _ = np.polyfit(x, series, 1)
        return slope
    
    for col in sensor_cols:
        df[f'{col}_trend'] = df.groupby('unit_id')[col].transform(
            lambda x: x.rolling(window=window, min_periods=2).apply(calc_slope, raw=True)
        ).fillna(0)
    
    return df


def preprocess_pipeline(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    max_rul: int = 125,
    add_rolling: bool = True,
    add_lags: bool = False,
    add_trends: bool = False,
    normalize: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Complete preprocessing pipeline for RUL prediction.
    
    Args:
        train_df: Training DataFrame
        test_df: Optional test DataFrame
        max_rul: Maximum RUL value for piece-wise linear target
        add_rolling: Whether to add rolling features
        add_lags: Whether to add lag features
        add_trends: Whether to add trend features
        normalize: Whether to normalize features
    
    Returns:
        Tuple of (processed_train, processed_test, preprocessing_info)
    """
    from .data_loader import add_rul_column
    
    preprocessing_info = {}
    
    # Step 1: Add RUL column to training data
    print("Step 1: Adding RUL column...")
    train_df = add_rul_column(train_df, max_rul=max_rul)
    
    # Step 2: Remove constant features
    print("Step 2: Removing constant features...")
    constant_cols = identify_constant_columns(train_df)
    preprocessing_info['constant_columns'] = constant_cols
    
    train_df = remove_constant_features(train_df, SENSORS_TO_DROP)
    if test_df is not None:
        test_df = remove_constant_features(test_df, SENSORS_TO_DROP)
    
    # Get sensor columns after removal
    sensor_cols = [col for col in train_df.columns if 'sensor' in col]
    preprocessing_info['sensor_columns'] = sensor_cols
    
    # Step 3: Add rolling features
    if add_rolling:
        print("Step 3: Adding rolling features...")
        train_df = add_rolling_features(train_df, sensor_cols, window_sizes=[5, 10])
        if test_df is not None:
            test_df = add_rolling_features(test_df, sensor_cols, window_sizes=[5, 10])
    
    # Step 4: Add lag features
    if add_lags:
        print("Step 4: Adding lag features...")
        train_df = add_lag_features(train_df, sensor_cols, lag_steps=[1, 5])
        if test_df is not None:
            test_df = add_lag_features(test_df, sensor_cols, lag_steps=[1, 5])
    
    # Step 5: Add trend features
    if add_trends:
        print("Step 5: Adding trend features...")
        train_df = add_trend_features(train_df, sensor_cols)
        if test_df is not None:
            test_df = add_trend_features(test_df, sensor_cols)
    
    # Step 6: Normalize features
    scaler = None
    if normalize:
        print("Step 6: Normalizing features...")
        train_df, test_df, scaler = normalize_features(train_df, test_df)
        preprocessing_info['scaler'] = scaler
    
    # Store feature names
    feature_cols = [
        col for col in train_df.columns 
        if col not in ['unit_id', 'cycle', 'RUL']
    ]
    preprocessing_info['feature_columns'] = feature_cols
    
    print(f"\nPreprocessing complete!")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Number of features: {len(feature_cols)}")
    
    return train_df, test_df, preprocessing_info


def prepare_train_test_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'RUL',
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare train/test split maintaining unit integrity.
    
    Args:
        df: Preprocessed DataFrame
        feature_cols: List of feature column names
        target_col: Target column name
        test_size: Fraction for test set
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    # Get unique units
    units = df['unit_id'].unique()
    
    # Split units (not samples) to maintain data integrity
    train_units, test_units = train_test_split(
        units, test_size=test_size, random_state=random_state
    )
    
    # Create train and test sets
    train_mask = df['unit_id'].isin(train_units)
    test_mask = df['unit_id'].isin(test_units)
    
    X_train = df.loc[train_mask, feature_cols].values
    X_test = df.loc[test_mask, feature_cols].values
    y_train = df.loc[train_mask, target_col].values
    y_test = df.loc[test_mask, target_col].values
    
    print(f"Train set: {len(X_train)} samples from {len(train_units)} units")
    print(f"Test set: {len(X_test)} samples from {len(test_units)} units")
    
    return X_train, X_test, y_train, y_test
