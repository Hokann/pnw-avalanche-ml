#!/usr/bin/env python3
"""
Exploratory Data Analysis for Avalanche Prediction Dataset
Generates correlation maps and feature importance visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data(filepath):
    """Load training data and prepare for analysis"""
    df = pd.read_csv(filepath)
    
    # Separate features and target
    feature_cols = [col for col in df.columns if col.startswith('weather_')]
    target_col = 'danger_level_lower'
    
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Clean feature names for better visualization
    X.columns = [col.replace('weather_', '').replace('(degC)', '').replace('(in)', '') 
                 for col in X.columns]
    
    return X, y, df

def plot_danger_level_distribution(y):
    """Plot distribution of avalanche danger levels"""
    plt.figure(figsize=(10, 6))
    
    # Count plot
    plt.subplot(1, 2, 1)
    danger_counts = y.value_counts().sort_index()
    bars = plt.bar(danger_counts.index, danger_counts.values, 
                   color=['green', 'yellow', 'orange', 'red', 'purple'][:len(danger_counts)])
    plt.xlabel('Avalanche Danger Level')
    plt.ylabel('Number of Days')
    plt.title('Distribution of Avalanche Danger Levels\n2020-2021 Season (Lower Elevation)')
    
    # Add count labels on bars
    for bar, count in zip(bars, danger_counts.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                str(count), ha='center', va='bottom')
    
    # Percentage plot
    plt.subplot(1, 2, 2)
    danger_pct = (danger_counts / len(y) * 100).round(1)
    bars = plt.bar(danger_pct.index, danger_pct.values,
                   color=['green', 'yellow', 'orange', 'red', 'purple'][:len(danger_pct)])
    plt.xlabel('Avalanche Danger Level')
    plt.ylabel('Percentage of Days')
    plt.title('Percentage Distribution')
    
    # Add percentage labels
    for bar, pct in zip(bars, danger_pct.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                f'{pct}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/danger_level_distribution.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_correlation_heatmap(X, y):
    """Create correlation heatmap between features and target"""
    # Calculate correlations with target
    correlations = []
    feature_names = []
    
    for col in X.columns:
        if X[col].dtype in ['float64', 'int64']:
            # Calculate both Pearson and Spearman correlations
            pearson_corr, _ = pearsonr(X[col], y)
            spearman_corr, _ = spearmanr(X[col], y)
            
            correlations.append({
                'feature': col,
                'pearson': pearson_corr,
                'spearman': spearman_corr,
                'abs_pearson': abs(pearson_corr)
            })
    
    corr_df = pd.DataFrame(correlations).sort_values('abs_pearson', ascending=False)
    
    # Plot top correlations
    plt.figure(figsize=(12, 8))
    top_features = corr_df.head(20)  # Top 20 features
    
    x_pos = np.arange(len(top_features))
    
    # Create horizontal bar plot
    bars = plt.barh(x_pos, top_features['pearson'], 
                    color=['red' if x < 0 else 'blue' for x in top_features['pearson']])
    
    plt.yticks(x_pos, top_features['feature'], fontsize=9)
    plt.xlabel('Correlation with Avalanche Danger Level')
    plt.title('Feature Correlations with Avalanche Danger Level\n(Top 20 Features by Absolute Correlation)')
    plt.grid(axis='x', alpha=0.3)
    
    # Add correlation values as text
    for i, (bar, corr) in enumerate(zip(bars, top_features['pearson'])):
        plt.text(corr + 0.01 if corr > 0 else corr - 0.01, bar.get_y() + bar.get_height()/2, 
                f'{corr:.3f}', ha='left' if corr > 0 else 'right', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/feature_correlations.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return corr_df

def plot_feature_correlation_matrix(X):
    """Plot correlation matrix between features"""
    # Select subset of most important features to avoid overcrowding
    important_features = [
        'PREC.I-1', 'precip_3day_total', 'precip_7day_total',
        'TAVG.D-1', 'TMAX.D-1', 'TMIN.D-1', 'temp_range',
        'WTEQ.I-1', 'swe_change_1day', 'SNWD.I-1', 'snow_depth_change_1day',
        'rain_on_snow', 'snow_density', 'is_freezing', 'temp_trend_3day'
    ]
    
    # Filter to available features
    available_features = [f for f in important_features if f in X.columns]
    X_subset = X[available_features]
    
    # Calculate correlation matrix
    corr_matrix = X_subset.corr()
    
    # Create heatmap
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle
    
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8}, fmt='.2f')
    
    plt.title('Feature Correlation Matrix\n(Key Weather Variables)')
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/feature_correlation_matrix.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance_rf(X, y):
    """Calculate and plot Random Forest feature importance"""
    # Prepare data
    X_clean = X.select_dtypes(include=[np.number]).fillna(0)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_clean, y)
    
    # Get feature importances
    importances = rf.feature_importances_
    feature_names = X_clean.columns
    
    # Create DataFrame and sort
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot top 20 features
    plt.figure(figsize=(12, 8))
    top_20 = importance_df.head(20)
    
    bars = plt.barh(range(len(top_20)), top_20['importance'], color='skyblue')
    plt.yticks(range(len(top_20)), top_20['feature'], fontsize=9)
    plt.xlabel('Random Forest Feature Importance')
    plt.title('Random Forest Feature Importance\n(Top 20 Features)')
    plt.grid(axis='x', alpha=0.3)
    
    # Add importance values as text
    for i, (bar, imp) in enumerate(zip(bars, top_20['importance'])):
        plt.text(imp + 0.002, bar.get_y() + bar.get_height()/2, 
                f'{imp:.3f}', ha='left', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/random_forest_importance.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return importance_df

def plot_key_feature_distributions(X, y):
    """Plot distributions of key features by danger level"""
    # Select key features based on correlation and domain knowledge
    key_features = [
        'precip_3day_total', 'precip_7day_total', 'TAVG.D-1',
        'swe_change_1day', 'rain_on_snow', 'temp_range'
    ]
    
    # Filter to available features
    available_key_features = [f for f in key_features if f in X.columns]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, feature in enumerate(available_key_features[:6]):
        ax = axes[i]
        
        # Create box plot for each danger level
        data_by_level = [X[y == level][feature].values for level in sorted(y.unique())]
        
        box_plot = ax.boxplot(data_by_level, labels=sorted(y.unique()), 
                             patch_artist=True)
        
        # Color boxes by danger level
        colors = ['green', 'yellow', 'orange', 'red', 'purple']
        for patch, color in zip(box_plot['boxes'], colors[:len(box_plot['boxes'])]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_xlabel('Avalanche Danger Level')
        ax.set_ylabel(feature)
        ax.set_title(f'{feature} by Danger Level')
        ax.grid(alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(available_key_features), 6):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/feature_distributions_by_danger.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def plot_temporal_patterns(df):
    """Plot temporal patterns in danger levels and key weather variables"""
    df_temp = df.copy()
    df_temp['forecast_date'] = pd.to_datetime(df_temp['forecast_date'])
    df_temp = df_temp.sort_values('forecast_date')
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # Plot 1: Danger level over time
    axes[0].plot(df_temp['forecast_date'], df_temp['danger_level_lower'], 
                'o-', linewidth=2, markersize=4, color='red')
    axes[0].set_ylabel('Avalanche Danger Level')
    axes[0].set_title('Avalanche Danger Level Over Time (2020-2021 Season)')
    axes[0].grid(alpha=0.3)
    axes[0].set_ylim(0.5, 4.5)
    
    # Plot 2: Precipitation patterns
    if 'weather_precip_3day_total' in df_temp.columns:
        axes[1].bar(df_temp['forecast_date'], df_temp['weather_precip_3day_total'], 
                   alpha=0.7, color='blue', width=1)
        axes[1].set_ylabel('3-Day Precipitation Total (in)')
        axes[1].set_title('3-Day Precipitation Totals')
        axes[1].grid(alpha=0.3)
    
    # Plot 3: Temperature trends
    if 'weather_TAVG.D-1 (degC)' in df_temp.columns:
        axes[2].plot(df_temp['forecast_date'], df_temp['weather_TAVG.D-1 (degC)'], 
                    'g-', linewidth=2, alpha=0.8)
        axes[2].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[2].set_ylabel('Average Temperature (°C)')
        axes[2].set_xlabel('Date')
        axes[2].set_title('Average Temperature Over Time')
        axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/Users/hokangillot/dev/pnw-avalanche-ml/plots/temporal_patterns.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_summary_report(corr_df, importance_df):
    """Create a summary report of key findings"""
    print("="*80)
    print("AVALANCHE PREDICTION EDA SUMMARY REPORT")
    print("="*80)
    
    print(f"\nTOP 10 FEATURES BY CORRELATION WITH DANGER LEVEL:")
    print("-" * 60)
    for i, row in corr_df.head(10).iterrows():
        print(f"{row['feature']:30s} | Correlation: {row['pearson']:6.3f}")
    
    print(f"\nTOP 10 FEATURES BY RANDOM FOREST IMPORTANCE:")
    print("-" * 60)
    for i, row in importance_df.head(10).iterrows():
        print(f"{row['feature']:30s} | Importance: {row['importance']:6.3f}")
    
    print(f"\nKEY INSIGHTS:")
    print("-" * 20)
    
    # Find precipitation-related features in top correlations
    precip_features = corr_df[corr_df['feature'].str.contains('precip|PREC')].head(3)
    if not precip_features.empty:
        print(f"• Precipitation features dominate correlations (top: {precip_features.iloc[0]['feature']})")
    
    # Find temperature-related features
    temp_features = corr_df[corr_df['feature'].str.contains('temp|TEMP|TAVG|TMAX|TMIN')].head(3)
    if not temp_features.empty:
        print(f"• Temperature trends are important (top: {temp_features.iloc[0]['feature']})")
    
    # Check for rain-on-snow
    ros_features = corr_df[corr_df['feature'].str.contains('rain_on_snow')]
    if not ros_features.empty:
        print(f"• Rain-on-snow events show correlation: {ros_features.iloc[0]['pearson']:.3f}")
    
    print("\n" + "="*80)

def main():
    """Main analysis function"""
    # Create plots directory
    import os
    os.makedirs('/Users/hokangillot/dev/pnw-avalanche-ml/plots', exist_ok=True)
    
    # Load data
    print("Loading and preparing data...")
    filepath = '/Users/hokangillot/dev/pnw-avalanche-ml/data/baker_lower_2020_2021_training.csv'
    X, y, df = load_and_prepare_data(filepath)
    
    print(f"Dataset shape: {X.shape}")
    print(f"Features: {len(X.columns)}")
    print(f"Samples: {len(y)}")
    
    # Generate all plots
    print("\nGenerating visualizations...")
    
    print("1. Danger level distribution...")
    plot_danger_level_distribution(y)
    
    print("2. Feature correlations...")
    corr_df = plot_correlation_heatmap(X, y)
    
    print("3. Feature correlation matrix...")
    plot_feature_correlation_matrix(X)
    
    print("4. Random Forest feature importance...")
    importance_df = plot_feature_importance_rf(X, y)
    
    print("5. Feature distributions by danger level...")
    plot_key_feature_distributions(X, y)
    
    print("6. Temporal patterns...")
    plot_temporal_patterns(df)
    
    # Generate summary report
    create_summary_report(corr_df, importance_df)
    
    print(f"\nAll plots saved to: /Users/hokangillot/dev/pnw-avalanche-ml/plots/")
    print("EDA analysis complete!")

if __name__ == "__main__":
    main()