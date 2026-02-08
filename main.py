"""
Main Pipeline
Complete RUL prediction pipeline from data loading to model evaluation
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import download_from_github, load_dataset, add_rul_column
from src.preprocessing import (
    remove_constant_features,
    normalize_features,
    add_rolling_features,
    SENSORS_TO_DROP
)
from src.models import (
    get_random_forest_model,
    get_xgboost_model,
    train_model,
    cross_validate_model,
    compare_models,
    get_feature_importance,
    save_model
)
from src.evaluation import (
    print_metrics_report,
    analyze_errors,
    get_predictions_by_rul_range
)
from src.visualization import (
    plot_predictions_vs_actual,
    plot_feature_importance,
    plot_model_comparison,
    get_figures_dir
)


def main(
    dataset_id: str = 'FD001',
    max_rul: int = 125,
    skip_download: bool = False
):
    """
    Run the complete RUL prediction pipeline.
    
    Args:
        dataset_id: NASA C-MAPSS dataset ID (FD001-FD004)
        max_rul: Maximum RUL value for piece-wise linear target
        skip_download: Skip dataset download if files exist
    """
    print("="*60)
    print("RUL PREDICTION PIPELINE")
    print("NASA Turbofan C-MAPSS Dataset")
    print("="*60)
    
    # =========================================================
    # Step 1: Data Loading
    # =========================================================
    print("\n[STEP 1] Loading Data...")
    
    if not skip_download:
        print("Downloading dataset...")
        download_from_github(dataset_id)
    
    train_df, test_df, rul_true = load_dataset(dataset_id)
    
    # =========================================================
    # Step 2: Preprocessing
    # =========================================================
    print("\n[STEP 2] Preprocessing...")
    
    # Add RUL column to training data
    train_df = add_rul_column(train_df, max_rul=max_rul)
    
    # Remove constant features
    train_df = remove_constant_features(train_df, SENSORS_TO_DROP)
    test_df = remove_constant_features(test_df, SENSORS_TO_DROP)
    
    # Get sensor columns
    sensor_cols = [col for col in train_df.columns if 'sensor' in col]
    
    # Add rolling features
    print("Adding rolling features...")
    train_df = add_rolling_features(train_df, sensor_cols, window_sizes=[5, 10])
    test_df = add_rolling_features(test_df, sensor_cols, window_sizes=[5, 10])
    
    # Normalize features
    print("Normalizing features...")
    train_df, test_df, scaler = normalize_features(train_df, test_df)
    
    # Prepare features and target
    feature_cols = [
        col for col in train_df.columns 
        if col not in ['unit_id', 'cycle', 'RUL']
    ]
    
    X_train = train_df[feature_cols].values
    y_train = train_df['RUL'].values
    
    print(f"\nFeatures shape: {X_train.shape}")
    print(f"Number of features: {len(feature_cols)}")
    
    # =========================================================
    # Step 3: Model Training and Comparison
    # =========================================================
    print("\n[STEP 3] Model Training and Comparison...")
    
    # Define models
    models = {
        'Random Forest': get_random_forest_model(),
        'XGBoost': get_xgboost_model()
    }
    
    # Cross-validate and compare
    comparison_df = compare_models(models, X_train, y_train, cv=5)
    
    # Plot comparison
    figures_dir = get_figures_dir()
    plot_model_comparison(
        comparison_df,
        save_path=figures_dir / 'model_comparison.png'
    )
    
    # =========================================================
    # Step 4: Train Best Model
    # =========================================================
    print("\n[STEP 4] Training Best Model...")
    
    # Get best model name
    best_model_name = comparison_df.iloc[0]['model']
    print(f"Best model: {best_model_name}")
    
    # Train on full training data
    best_model = models[best_model_name]
    best_model = train_model(best_model, X_train, y_train)
    
    # Save model
    save_model(best_model, f'best_model_{dataset_id.lower()}')
    
    # =========================================================
    # Step 5: Evaluate on Training Data
    # =========================================================
    print("\n[STEP 5] Evaluation on Training Data...")
    
    y_pred_train = best_model.predict(X_train)
    
    metrics = print_metrics_report(y_train, y_pred_train, best_model_name)
    error_analysis = analyze_errors(y_train, y_pred_train)
    
    # Plot predictions vs actual
    plot_predictions_vs_actual(
        y_train, y_pred_train,
        model_name=best_model_name,
        save_path=figures_dir / 'predictions_vs_actual.png'
    )
    
    # =========================================================
    # Step 6: Feature Importance
    # =========================================================
    print("\n[STEP 6] Feature Importance Analysis...")
    
    importance_df = get_feature_importance(best_model, feature_cols)
    print("\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))
    
    plot_feature_importance(
        importance_df,
        top_n=20,
        model_name=best_model_name,
        save_path=figures_dir / 'feature_importance.png'
    )
    
    # =========================================================
    # Step 7: Test Set Evaluation
    # =========================================================
    print("\n[STEP 7] Test Set Evaluation...")
    
    # Get last cycle for each unit in test set
    last_cycle_idx = test_df.groupby('unit_id')['cycle'].idxmax()
    X_test_last = test_df.loc[last_cycle_idx, feature_cols].values
    
    # Predict RUL for last cycle
    y_pred_test = best_model.predict(X_test_last)
    
    # Evaluate
    test_metrics = print_metrics_report(
        rul_true.values,
        y_pred_test,
        f"{best_model_name} (Test Set)"
    )
    
    # Performance by RUL range
    print("\nPerformance by RUL Range:")
    range_perf = get_predictions_by_rul_range(rul_true.values, y_pred_test)
    print(range_perf.to_string(index=False))
    
    # =========================================================
    # Summary
    # =========================================================
    print("\n" + "="*60)
    print("PIPELINE COMPLETE")
    print("="*60)
    print(f"\nBest Model: {best_model_name}")
    print(f"Test RMSE: {test_metrics['rmse']:.2f} cycles")
    print(f"Test R²: {test_metrics['r2']:.4f}")
    print(f"NASA Score: {test_metrics['nasa_score']:.2f}")
    print(f"\nModel saved to: models/best_model_{dataset_id.lower()}.pkl")
    print(f"Figures saved to: {figures_dir}")
    
    return {
        'best_model': best_model,
        'best_model_name': best_model_name,
        'comparison_df': comparison_df,
        'train_metrics': metrics,
        'test_metrics': test_metrics,
        'feature_importance': importance_df
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='RUL Prediction Pipeline for NASA Turbofan Dataset'
    )
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        default='FD001',
        choices=['FD001', 'FD002', 'FD003', 'FD004'],
        help='Dataset ID (default: FD001)'
    )
    parser.add_argument(
        '--max-rul', '-m',
        type=int,
        default=125,
        help='Maximum RUL value for piece-wise linear target (default: 125)'
    )
    parser.add_argument(
        '--skip-download', '-s',
        action='store_true',
        help='Skip dataset download if files already exist'
    )
    
    args = parser.parse_args()
    
    results = main(
        dataset_id=args.dataset,
        max_rul=args.max_rul,
        skip_download=args.skip_download
    )
