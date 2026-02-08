"""
Tests for models module
"""

import pytest
import numpy as np
from sklearn.datasets import make_regression

from src.models import (
    get_random_forest_model,
    get_xgboost_model,
    train_model,
    cross_validate_model,
    get_feature_importance
)


@pytest.fixture
def regression_data():
    """Create sample regression data for testing."""
    X, y = make_regression(
        n_samples=200,
        n_features=10,
        noise=10,
        random_state=42
    )
    return X, y


@pytest.fixture
def feature_names():
    """Feature names for testing."""
    return [f'feature_{i}' for i in range(10)]


class TestRandomForestModel:
    """Tests for Random Forest model."""
    
    def test_model_creation(self):
        model = get_random_forest_model()
        assert model is not None
        assert model.n_estimators == 100
    
    def test_model_training(self, regression_data):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        trained_model = train_model(model, X, y)
        
        # Check that model can make predictions
        predictions = trained_model.predict(X[:5])
        assert len(predictions) == 5
    
    def test_model_predictions_shape(self, regression_data):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        model = train_model(model, X, y)
        
        predictions = model.predict(X)
        assert predictions.shape == y.shape


class TestXGBoostModel:
    """Tests for XGBoost model."""
    
    def test_model_creation(self):
        model = get_xgboost_model()
        assert model is not None
        assert model.n_estimators == 200
    
    def test_model_training(self, regression_data):
        X, y = regression_data
        model = get_xgboost_model(n_estimators=10)
        trained_model = train_model(model, X, y)
        
        predictions = trained_model.predict(X[:5])
        assert len(predictions) == 5


class TestCrossValidation:
    """Tests for cross-validation."""
    
    def test_cross_validate_returns_dict(self, regression_data):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        
        results = cross_validate_model(model, X, y, cv=3)
        
        assert isinstance(results, dict)
        assert 'mean_score' in results
        assert 'std_score' in results
        assert 'all_scores' in results
    
    def test_cross_validate_scores_length(self, regression_data):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        cv_folds = 3
        
        results = cross_validate_model(model, X, y, cv=cv_folds)
        
        assert len(results['all_scores']) == cv_folds


class TestFeatureImportance:
    """Tests for feature importance."""
    
    def test_feature_importance_shape(self, regression_data, feature_names):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        model = train_model(model, X, y)
        
        importance_df = get_feature_importance(model, feature_names)
        
        assert len(importance_df) == len(feature_names)
        assert 'feature' in importance_df.columns
        assert 'importance' in importance_df.columns
    
    def test_feature_importance_sorted(self, regression_data, feature_names):
        X, y = regression_data
        model = get_random_forest_model(n_estimators=10)
        model = train_model(model, X, y)
        
        importance_df = get_feature_importance(model, feature_names)
        
        # Check that it's sorted in descending order
        importances = importance_df['importance'].values
        assert all(importances[i] >= importances[i+1] 
                   for i in range(len(importances)-1))
