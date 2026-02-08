"""
Evaluation Module
Metrics and evaluation functions for RUL prediction
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Any, Tuple


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Square Error.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        RMSE value
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        MAE value
    """
    return mean_absolute_error(y_true, y_pred)


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R-squared score.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        R² value
    """
    return r2_score(y_true, y_pred)


def nasa_scoring_function(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate NASA's asymmetric scoring function for RUL prediction.
    
    This function penalizes late predictions (underestimating RUL) more 
    heavily than early predictions (overestimating RUL), as late predictions
    can lead to unexpected failures.
    
    S = sum( exp(-d/13) - 1 ) for d < 0 (late prediction)
    S = sum( exp(d/10) - 1 )  for d >= 0 (early prediction)
    
    where d = predicted_RUL - true_RUL
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        NASA score (lower is better)
    """
    d = y_pred - y_true
    
    # Late predictions (d < 0): heavier penalty
    late_mask = d < 0
    late_score = np.sum(np.exp(-d[late_mask] / 13) - 1)
    
    # Early predictions (d >= 0): lighter penalty
    early_mask = d >= 0
    early_score = np.sum(np.exp(d[early_mask] / 10) - 1)
    
    return late_score + early_score


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate all evaluation metrics for RUL prediction.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        Dictionary with all metrics
    """
    metrics = {
        'rmse': calculate_rmse(y_true, y_pred),
        'mae': calculate_mae(y_true, y_pred),
        'r2': calculate_r2(y_true, y_pred),
        'nasa_score': nasa_scoring_function(y_true, y_pred)
    }
    
    return metrics


def print_metrics_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, float]:
    """
    Print a formatted metrics report.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Name of the model for display
    
    Returns:
        Dictionary with all metrics
    """
    metrics = calculate_all_metrics(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Report: {model_name}")
    print('='*50)
    print(f"  RMSE:        {metrics['rmse']:.2f} cycles")
    print(f"  MAE:         {metrics['mae']:.2f} cycles")
    print(f"  R² Score:    {metrics['r2']:.4f}")
    print(f"  NASA Score:  {metrics['nasa_score']:.2f}")
    print('='*50)
    
    return metrics


def evaluate_test_predictions(
    test_df: pd.DataFrame,
    y_pred_last: np.ndarray,
    rul_true: pd.Series
) -> Dict[str, float]:
    """
    Evaluate predictions on the test set using only the last observation per unit.
    
    In the NASA C-MAPSS test set, we only predict RUL for the last cycle of each unit.
    
    Args:
        test_df: Test DataFrame
        y_pred_last: Predictions for last cycle of each unit
        rul_true: True RUL values from RUL file
    
    Returns:
        Dictionary with metrics
    """
    # Ensure we have one prediction per unit
    n_units = test_df['unit_id'].nunique()
    
    if len(y_pred_last) != n_units:
        raise ValueError(
            f"Expected {n_units} predictions (one per unit), "
            f"got {len(y_pred_last)}"
        )
    
    if len(rul_true) != n_units:
        raise ValueError(
            f"Expected {n_units} true RUL values, got {len(rul_true)}"
        )
    
    return print_metrics_report(
        rul_true.values,
        y_pred_last,
        "Test Set (Last Cycle)"
    )


def analyze_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, Any]:
    """
    Analyze prediction errors in detail.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
    
    Returns:
        Dictionary with error analysis
    """
    errors = y_pred - y_true
    
    analysis = {
        'mean_error': np.mean(errors),
        'std_error': np.std(errors),
        'min_error': np.min(errors),
        'max_error': np.max(errors),
        'median_error': np.median(errors),
        'pct_underestimate': (errors < 0).mean() * 100,
        'pct_overestimate': (errors > 0).mean() * 100,
        'pct_within_10': (np.abs(errors) <= 10).mean() * 100,
        'pct_within_20': (np.abs(errors) <= 20).mean() * 100,
    }
    
    print("\n" + "="*50)
    print("Error Analysis")
    print("="*50)
    print(f"  Mean Error:          {analysis['mean_error']:.2f} cycles")
    print(f"  Std Error:           {analysis['std_error']:.2f} cycles")
    print(f"  Error Range:         [{analysis['min_error']:.1f}, {analysis['max_error']:.1f}]")
    print(f"  Median Error:        {analysis['median_error']:.2f} cycles")
    print(f"  % Underestimate:     {analysis['pct_underestimate']:.1f}%")
    print(f"  % Overestimate:      {analysis['pct_overestimate']:.1f}%")
    print(f"  % Within ±10 cycles: {analysis['pct_within_10']:.1f}%")
    print(f"  % Within ±20 cycles: {analysis['pct_within_20']:.1f}%")
    print("="*50)
    
    return analysis


def get_predictions_by_rul_range(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ranges: list = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 125)]
) -> pd.DataFrame:
    """
    Analyze prediction performance by RUL range.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        ranges: List of (min, max) tuples defining RUL ranges
    
    Returns:
        DataFrame with metrics per range
    """
    results = []
    
    for min_rul, max_rul in ranges:
        mask = (y_true >= min_rul) & (y_true < max_rul)
        
        if mask.sum() == 0:
            continue
        
        y_true_range = y_true[mask]
        y_pred_range = y_pred[mask]
        
        results.append({
            'rul_range': f'{min_rul}-{max_rul}',
            'n_samples': mask.sum(),
            'rmse': calculate_rmse(y_true_range, y_pred_range),
            'mae': calculate_mae(y_true_range, y_pred_range)
        })
    
    return pd.DataFrame(results)
