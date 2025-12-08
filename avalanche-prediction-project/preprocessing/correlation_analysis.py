"""
Correlation Analysis between meteorological features, elevation, and avalanche danger level.
This script loads the combined multi-elevation dataset, analyzes the correlation between weather features, elevation, and the avalanche danger level.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def loadDataset():
    """Load the combined multi-elevation dataset for correlation analysis."""
    dataset_path = Path('../data/datasets/northcascades_multi_elevation_training.csv')
    try:
        df = pd.read_csv(dataset_path)
        print(f"Successfully loaded dataset")
        return df
    except FileNotFoundError:
        print("Please ensure you have run the necessary data preparation scripts.")
        return None

def analyzeCorrelation(df):
    """
    Prints feature correlation with the danger level and
    generates a heatmap of the correlation matrix.
    """

    # Select only numeric columns for correlation calculation (all except weather date)
    df = df.select_dtypes(include=np.number)

    # Calculate correlation with the target variable 'danger_level'
    correlation_matrix = df.corr()
    danger_correlation = correlation_matrix['danger_level'].sort_values(ascending=False)
    print(danger_correlation)

    # Generate and save a heatmap of the correlation matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
    plt.title('Feature Correlation Matrix', fontsize=16)
    plt.tight_layout()
    
    output_path = '../plots/feature_correlation_heatmap.png'
    plt.savefig(output_path, dpi=300)
    print(f"\nSaved correlation heatmap to: {output_path}")

df = loadDataset()
analyzeCorrelation(df)