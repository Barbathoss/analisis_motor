"""
Data Loader Module
Handles downloading and loading the NASA C-MAPSS Turbofan dataset
"""

import os
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# Column names for the dataset
COLUMN_NAMES = [
    'unit_id', 'cycle',
    'op_setting_1', 'op_setting_2', 'op_setting_3',
    'sensor_1', 'sensor_2', 'sensor_3', 'sensor_4', 'sensor_5',
    'sensor_6', 'sensor_7', 'sensor_8', 'sensor_9', 'sensor_10',
    'sensor_11', 'sensor_12', 'sensor_13', 'sensor_14', 'sensor_15',
    'sensor_16', 'sensor_17', 'sensor_18', 'sensor_19', 'sensor_20',
    'sensor_21'
]

# NASA C-MAPSS dataset URLs (mirrors)
DATASET_URLS = {
    'kaggle': 'https://www.kaggle.com/api/v1/datasets/download/behrad3d/nasa-cmaps',
    'github': 'https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData/'
}


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def get_data_dir(subdir: str = 'raw') -> Path:
    """Get the data directory path."""
    data_dir = get_project_root() / 'data' / subdir
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def download_from_github(dataset_id: str = 'FD001') -> bool:
    """
    Download individual dataset files from GitHub mirror.
    
    Args:
        dataset_id: Dataset identifier (FD001, FD002, FD003, FD004)
    
    Returns:
        True if download successful, False otherwise
    """
    base_url = DATASET_URLS['github']
    files = [f'train_{dataset_id}.txt', f'test_{dataset_id}.txt', f'RUL_{dataset_id}.txt']
    data_dir = get_data_dir('raw')
    
    for filename in files:
        url = f"{base_url}{filename}"
        filepath = data_dir / filename
        
        if filepath.exists():
            print(f"File already exists: {filename}")
            continue
            
        try:
            print(f"Downloading {filename}...")
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded: {filename}")
            
        except requests.RequestException as e:
            print(f"Error downloading {filename}: {e}")
            return False
    
    return True


def load_dataset(
    dataset_id: str = 'FD001',
    data_dir: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Load the NASA C-MAPSS dataset.
    
    Args:
        dataset_id: Dataset identifier (FD001, FD002, FD003, FD004)
        data_dir: Optional custom data directory
    
    Returns:
        Tuple of (train_df, test_df, rul_series)
    """
    if data_dir is None:
        data_dir = get_data_dir('raw')
    
    # File paths
    train_path = data_dir / f'train_{dataset_id}.txt'
    test_path = data_dir / f'test_{dataset_id}.txt'
    rul_path = data_dir / f'RUL_{dataset_id}.txt'
    
    # Check if files exist
    for path in [train_path, test_path, rul_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}\n"
                f"Please download the dataset first using download_dataset()"
            )
    
    # Load training data
    train_df = pd.read_csv(
        train_path,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES
    )
    
    # Load test data
    test_df = pd.read_csv(
        test_path,
        sep=r'\s+',
        header=None,
        names=COLUMN_NAMES
    )
    
    # Load RUL values
    rul_series = pd.read_csv(
        rul_path,
        sep=r'\s+',
        header=None,
        names=['RUL']
    )['RUL']
    
    print(f"Dataset {dataset_id} loaded successfully:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    print(f"  Number of training units: {train_df['unit_id'].nunique()}")
    print(f"  Number of test units: {test_df['unit_id'].nunique()}")
    
    return train_df, test_df, rul_series


def add_rul_column(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """
    Add RUL (Remaining Useful Life) column to the dataframe.
    
    Uses piece-wise linear degradation model with a maximum RUL cap.
    Early in life, RUL is capped at max_rul (machine is "healthy").
    
    Args:
        df: DataFrame with unit_id and cycle columns
        max_rul: Maximum RUL value (cap for early life)
    
    Returns:
        DataFrame with added RUL column
    """
    df = df.copy()
    
    # Calculate max cycle for each unit
    max_cycles = df.groupby('unit_id')['cycle'].max()
    
    # Map max cycles to each row
    df['max_cycle'] = df['unit_id'].map(max_cycles)
    
    # Calculate RUL with piece-wise linear (capped at max_rul)
    df['RUL'] = df['max_cycle'] - df['cycle']
    df['RUL'] = df['RUL'].clip(upper=max_rul)
    
    # Drop helper column
    df = df.drop('max_cycle', axis=1)
    
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Validate the loaded dataset and return statistics.
    
    Args:
        df: DataFrame to validate
    
    Returns:
        Dictionary with validation results
    """
    stats = {
        'total_samples': len(df),
        'num_units': df['unit_id'].nunique(),
        'num_features': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'cycle_range': (df['cycle'].min(), df['cycle'].max()),
        'sensor_columns': [col for col in df.columns if 'sensor' in col],
    }
    
    # Check for constant sensors (zero variance)
    sensor_cols = stats['sensor_columns']
    constant_sensors = [
        col for col in sensor_cols
        if df[col].std() < 1e-6
    ]
    stats['constant_sensors'] = constant_sensors
    
    return stats


if __name__ == '__main__':
    # Example usage
    print("Downloading NASA C-MAPSS FD001 dataset...")
    success = download_from_github('FD001')
    
    if success:
        print("\nLoading dataset...")
        train_df, test_df, rul = load_dataset('FD001')
        
        print("\nAdding RUL column to training data...")
        train_df = add_rul_column(train_df)
        
        print("\nValidating dataset...")
        stats = validate_dataset(train_df)
        print(f"Validation results: {stats}")
