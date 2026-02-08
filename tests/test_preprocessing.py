"""
Tests for preprocessing module
"""

import pytest
import numpy as np
import pandas as pd
from src.preprocessing import (
    identify_constant_columns,
    remove_constant_features,
    add_rolling_features,
    add_lag_features,
    normalize_features
)


@pytest.fixture
def sample_df():
    """Create a sample dataframe for testing."""
    np.random.seed(42)
    n_samples = 100
    
    return pd.DataFrame({
        'unit_id': np.repeat([1, 2], n_samples // 2),
        'cycle': np.tile(range(1, n_samples // 2 + 1), 2),
        'sensor_1': np.random.randn(n_samples),
        'sensor_2': np.random.randn(n_samples) * 2 + 10,
        'sensor_constant': np.ones(n_samples) * 5,  # Constant column
        'op_setting_1': np.random.randn(n_samples) * 0.1
    })


class TestIdentifyConstantColumns:
    """Tests for identify_constant_columns function."""
    
    def test_identifies_constant_column(self, sample_df):
        constant_cols = identify_constant_columns(sample_df)
        assert 'sensor_constant' in constant_cols
    
    def test_does_not_identify_varying_columns(self, sample_df):
        constant_cols = identify_constant_columns(sample_df)
        assert 'sensor_1' not in constant_cols
        assert 'sensor_2' not in constant_cols


class TestRemoveConstantFeatures:
    """Tests for remove_constant_features function."""
    
    def test_removes_specified_columns(self, sample_df):
        result = remove_constant_features(sample_df, ['sensor_constant'])
        assert 'sensor_constant' not in result.columns
    
    def test_preserves_other_columns(self, sample_df):
        result = remove_constant_features(sample_df, ['sensor_constant'])
        assert 'sensor_1' in result.columns
        assert 'sensor_2' in result.columns


class TestAddRollingFeatures:
    """Tests for add_rolling_features function."""
    
    def test_adds_rolling_columns(self, sample_df):
        result = add_rolling_features(
            sample_df,
            sensor_cols=['sensor_1'],
            window_sizes=[5]
        )
        assert 'sensor_1_roll_mean_5' in result.columns
        assert 'sensor_1_roll_std_5' in result.columns
    
    def test_rolling_mean_calculation(self, sample_df):
        result = add_rolling_features(
            sample_df,
            sensor_cols=['sensor_1'],
            window_sizes=[3]
        )
        # Check that rolling mean is calculated correctly
        assert not result['sensor_1_roll_mean_3'].isnull().all()


class TestAddLagFeatures:
    """Tests for add_lag_features function."""
    
    def test_adds_lag_columns(self, sample_df):
        result = add_lag_features(
            sample_df,
            sensor_cols=['sensor_1'],
            lag_steps=[1, 2]
        )
        assert 'sensor_1_lag_1' in result.columns
        assert 'sensor_1_lag_2' in result.columns


class TestNormalizeFeatures:
    """Tests for normalize_features function."""
    
    def test_standard_normalization(self, sample_df):
        train_norm, _, scaler = normalize_features(
            sample_df,
            method='standard',
            exclude_cols=['unit_id', 'cycle']
        )
        
        # Check that normalized columns have mean ~0 and std ~1
        for col in ['sensor_1', 'sensor_2']:
            assert abs(train_norm[col].mean()) < 0.1
            assert abs(train_norm[col].std() - 1) < 0.1
    
    def test_minmax_normalization(self, sample_df):
        train_norm, _, scaler = normalize_features(
            sample_df,
            method='minmax',
            exclude_cols=['unit_id', 'cycle']
        )
        
        # Check that values are between 0 and 1
        for col in ['sensor_1', 'sensor_2']:
            assert train_norm[col].min() >= 0
            assert train_norm[col].max() <= 1
    
    def test_excludes_specified_columns(self, sample_df):
        train_norm, _, _ = normalize_features(
            sample_df,
            exclude_cols=['unit_id', 'cycle', 'sensor_1']
        )
        
        # sensor_1 should not be normalized
        np.testing.assert_array_almost_equal(
            train_norm['sensor_1'].values,
            sample_df['sensor_1'].values
        )
