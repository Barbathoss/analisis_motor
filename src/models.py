"""
Models Module
Machine Learning models for RUL prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
import xgboost as xgb
import joblib
from pathlib import Path
from typing import Dict, Any, Optional, Tuple


def get_random_forest_model(
    n_estimators: int = 100,
    max_depth: int = 15,
    min_samples_split: int = 5,
    random_state: int = 42,
    **kwargs
) -> RandomForestRegressor:
    """
    Create a Random Forest Regressor with default parameters.
    
    Args:
        n_estimators: Number of trees
        max_depth: Maximum tree depth
        min_samples_split: Minimum samples required to split
        random_state: Random seed
        **kwargs: Additional parameters
    
    Returns:
        Configured RandomForestRegressor
    """
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
        n_jobs=-1,
        **kwargs
    )


def get_xgboost_model(
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    random_state: int = 42,
    **kwargs
) -> xgb.XGBRegressor:
    """
    Create an XGBoost Regressor with default parameters.
    
    Args:
        n_estimators: Number of boosting rounds
        max_depth: Maximum tree depth
        learning_rate: Boosting learning rate
        subsample: Subsample ratio of training instances
        colsample_bytree: Subsample ratio of columns
        random_state: Random seed
        **kwargs: Additional parameters
    
    Returns:
        Configured XGBRegressor
    """
    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
        **kwargs
    )


def train_model(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None
) -> Any:
    """
    Train a model on the provided data.
    
    Args:
        model: Sklearn-compatible model
        X_train: Training features
        y_train: Training targets
        X_val: Optional validation features
        y_val: Optional validation targets
    
    Returns:
        Trained model
    """
    print(f"Training {model.__class__.__name__}...")
    
    # For XGBoost, we can use early stopping with validation set
    if isinstance(model, xgb.XGBRegressor) and X_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
    else:
        model.fit(X_train, y_train)
    
    print(f"Training complete!")
    return model


def cross_validate_model(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5,
    scoring: str = 'neg_root_mean_squared_error'
) -> Dict[str, float]:
    """
    Perform cross-validation on a model.
    
    Args:
        model: Sklearn-compatible model
        X: Features
        y: Targets
        cv: Number of folds
        scoring: Scoring metric
    
    Returns:
        Dictionary with cross-validation results
    """
    print(f"Cross-validating {model.__class__.__name__} ({cv}-fold)...")
    
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    
    # Convert negative scores to positive for RMSE
    if 'neg_' in scoring:
        scores = -scores
    
    results = {
        'mean_score': scores.mean(),
        'std_score': scores.std(),
        'all_scores': scores.tolist()
    }
    
    print(f"  Mean RMSE: {results['mean_score']:.2f} (+/- {results['std_score']:.2f})")
    
    return results


def optimize_hyperparameters(
    model,
    X: np.ndarray,
    y: np.ndarray,
    param_grid: Dict[str, list],
    cv: int = 3,
    scoring: str = 'neg_root_mean_squared_error'
) -> Tuple[Any, Dict[str, Any]]:
    """
    Perform grid search hyperparameter optimization.
    
    Args:
        model: Sklearn-compatible model
        X: Training features
        y: Training targets
        param_grid: Dictionary of parameter ranges
        cv: Number of folds
        scoring: Scoring metric
    
    Returns:
        Tuple of (best_model, best_params)
    """
    print(f"Optimizing hyperparameters for {model.__class__.__name__}...")
    print(f"Parameter grid: {param_grid}")
    
    grid_search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X, y)
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best score (neg RMSE): {grid_search.best_score_:.2f}")
    
    return grid_search.best_estimator_, grid_search.best_params_


def get_feature_importance(
    model,
    feature_names: list
) -> pd.DataFrame:
    """
    Extract feature importance from a trained model.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
    
    Returns:
        DataFrame with feature importances sorted by importance
    """
    if not hasattr(model, 'feature_importances_'):
        raise ValueError("Model does not have feature_importances_ attribute")
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return importance_df


def save_model(
    model,
    model_name: str,
    models_dir: Optional[Path] = None
) -> Path:
    """
    Save a trained model to disk.
    
    Args:
        model: Trained model
        model_name: Name for the saved model file
        models_dir: Directory to save model (default: project models folder)
    
    Returns:
        Path to saved model
    """
    if models_dir is None:
        models_dir = Path(__file__).parent.parent / 'models'
    
    models_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = models_dir / f"{model_name}.pkl"
    joblib.dump(model, filepath)
    print(f"Model saved to: {filepath}")
    
    return filepath


def load_model(model_name: str, models_dir: Optional[Path] = None) -> Any:
    """
    Load a saved model from disk.
    
    Args:
        model_name: Name of the model file (without extension)
        models_dir: Directory containing models
    
    Returns:
        Loaded model
    """
    if models_dir is None:
        models_dir = Path(__file__).parent.parent / 'models'
    
    filepath = models_dir / f"{model_name}.pkl"
    
    if not filepath.exists():
        raise FileNotFoundError(f"Model not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"Model loaded from: {filepath}")
    
    return model


def compare_models(
    models: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    cv: int = 5
) -> pd.DataFrame:
    """
    Compare multiple models using cross-validation.
    
    Args:
        models: Dictionary of {model_name: model}
        X: Features
        y: Targets
        cv: Number of folds
    
    Returns:
        DataFrame with comparison results
    """
    results = []
    
    for name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Evaluating: {name}")
        print('='*50)
        
        cv_results = cross_validate_model(model, X, y, cv=cv)
        
        results.append({
            'model': name,
            'mean_rmse': cv_results['mean_score'],
            'std_rmse': cv_results['std_score']
        })
    
    comparison_df = pd.DataFrame(results).sort_values('mean_rmse')
    
    print(f"\n{'='*50}")
    print("Model Comparison Summary:")
    print('='*50)
    print(comparison_df.to_string(index=False))
    
    return comparison_df
