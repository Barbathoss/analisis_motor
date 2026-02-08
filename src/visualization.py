"""
Visualization Module
Plotting functions for RUL prediction analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Any


# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def get_figures_dir() -> Path:
    """Get the figures directory path."""
    figures_dir = Path(__file__).parent.parent / 'reports' / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir


def plot_sensor_trends(
    df: pd.DataFrame,
    unit_ids: List[int],
    sensor_cols: Optional[List[str]] = None,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot sensor trends over time for selected units.
    
    Args:
        df: DataFrame with sensor data
        unit_ids: List of unit IDs to plot
        sensor_cols: List of sensor columns to plot
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    if sensor_cols is None:
        sensor_cols = [col for col in df.columns if 'sensor' in col][:6]
    
    n_cols = 3
    n_rows = (len(sensor_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(unit_ids)))
    
    for idx, sensor in enumerate(sensor_cols):
        ax = axes[idx]
        
        for unit_id, color in zip(unit_ids, colors):
            unit_data = df[df['unit_id'] == unit_id]
            ax.plot(
                unit_data['cycle'],
                unit_data[sensor],
                alpha=0.7,
                color=color,
                label=f'Unit {unit_id}'
            )
        
        ax.set_xlabel('Cycle')
        ax.set_ylabel(sensor)
        ax.set_title(f'{sensor} Over Time')
        
        if idx == 0:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Hide empty subplots
    for idx in range(len(sensor_cols), len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_rul_distribution(
    df: pd.DataFrame,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot the distribution of RUL values.
    
    Args:
        df: DataFrame with RUL column
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df['RUL'], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('RUL (cycles)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of RUL Values')
    axes[0].axvline(df['RUL'].mean(), color='red', linestyle='--', 
                    label=f'Mean: {df["RUL"].mean():.1f}')
    axes[0].legend()
    
    # Box plot by unit
    unit_max_rul = df.groupby('unit_id')['RUL'].max()
    axes[1].boxplot(unit_max_rul)
    axes[1].set_ylabel('Max RUL per Unit (cycles)')
    axes[1].set_title('Distribution of Max RUL Across Units')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_predictions_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot predicted vs actual RUL values.
    
    Args:
        y_true: True RUL values
        y_pred: Predicted RUL values
        model_name: Name of the model
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.3, s=10)
    
    # Perfect prediction line
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([0, max_val], [0, max_val], 'r--', label='Perfect Prediction')
    
    ax.set_xlabel('Actual RUL (cycles)')
    ax.set_ylabel('Predicted RUL (cycles)')
    ax.set_title(f'{model_name}: Predicted vs Actual RUL')
    ax.legend()
    ax.set_aspect('equal')
    
    # Error distribution
    ax = axes[1]
    errors = y_pred - y_true
    ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', label='Zero Error')
    ax.axvline(errors.mean(), color='green', linestyle='--', 
               label=f'Mean Error: {errors.mean():.1f}')
    ax.set_xlabel('Prediction Error (cycles)')
    ax.set_ylabel('Frequency')
    ax.set_title(f'{model_name}: Error Distribution')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    model_name: str = "Model",
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot feature importance.
    
    Args:
        importance_df: DataFrame with 'feature' and 'importance' columns
        top_n: Number of top features to display
        model_name: Name of the model
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    # Get top N features
    top_features = importance_df.head(top_n)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_features['importance'], align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features['feature'])
    ax.invert_yaxis()
    ax.set_xlabel('Importance')
    ax.set_title(f'{model_name}: Top {top_n} Feature Importances')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_degradation_with_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    unit_id: int,
    sensor_col: str = 'sensor_2',
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot sensor degradation with RUL predictions for a single unit.
    
    Args:
        df: DataFrame with sensor and RUL data
        y_pred: Predicted RUL values (aligned with df)
        unit_id: Unit ID to plot
        sensor_col: Sensor column to plot
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    unit_mask = df['unit_id'] == unit_id
    unit_data = df[unit_mask].copy()
    unit_pred = y_pred[unit_mask] if len(y_pred) == len(df) else y_pred
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    
    # Sensor degradation
    axes[0].plot(unit_data['cycle'], unit_data[sensor_col], 
                 'b-', linewidth=2, label=sensor_col)
    axes[0].set_ylabel(sensor_col)
    axes[0].set_title(f'Unit {unit_id}: Sensor Degradation and RUL Prediction')
    axes[0].legend()
    
    # RUL: actual vs predicted
    if 'RUL' in unit_data.columns:
        axes[1].plot(unit_data['cycle'], unit_data['RUL'], 
                     'g-', linewidth=2, label='Actual RUL')
    
    if len(unit_pred) == len(unit_data):
        axes[1].plot(unit_data['cycle'], unit_pred, 
                     'r--', linewidth=2, label='Predicted RUL')
    
    axes[1].set_xlabel('Cycle')
    axes[1].set_ylabel('RUL (cycles)')
    axes[1].legend()
    axes[1].set_ylim(bottom=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot correlation matrix heatmap.
    
    Args:
        df: DataFrame with numeric columns
        cols: Optional list of columns to include
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    corr_matrix = df[cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=False,
        cmap='coolwarm',
        center=0,
        ax=ax,
        square=True,
        linewidths=0.5
    )
    
    ax.set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot model comparison bar chart.
    
    Args:
        comparison_df: DataFrame with 'model', 'mean_rmse', 'std_rmse' columns
        save_path: Optional path to save figure
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(comparison_df))
    width = 0.6
    
    bars = ax.bar(
        x,
        comparison_df['mean_rmse'],
        width,
        yerr=comparison_df['std_rmse'],
        capsize=5,
        color=plt.cm.Set2(np.linspace(0, 1, len(comparison_df)))
    )
    
    ax.set_ylabel('RMSE (cycles)')
    ax.set_title('Model Comparison: Cross-Validation RMSE')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df['model'])
    
    # Add value labels on bars
    for bar, val in zip(bars, comparison_df['mean_rmse']):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            bar.get_height() + 1,
            f'{val:.1f}',
            ha='center',
            va='bottom',
            fontweight='bold'
        )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig
