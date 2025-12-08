"""
Analyzes class distribution across different elevations and datasets
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def loadDatasets():
    """Load all training datasets"""
    common_path = Path('../data/datasets')
    
    datasets = {
        'lower': pd.read_csv(common_path / 'northcascades_lower_training.csv'),
        'middle': pd.read_csv(common_path / 'northcascades_middle_training.csv'), 
        'upper': pd.read_csv(common_path / 'northcascades_upper_training.csv'),
        'multi_elevation': pd.read_csv(common_path / 'northcascades_multi_elevation_training.csv')
    }
    
    return datasets

def printDistributions(distribution):
    """Print class distribution with counts and percentages"""
    total = distribution.sum()
    for level, count in distribution.items():
        pct = (count / total) * 100
        print(f"  Class {level}: {count:4d} ({pct:5.1f}%)")

def analyzeClassDistributions(datasets):
    """Analyze class distribution across elevations for both multiclass and binary classification. Considers multi elevation dataset as well."""  
    results = {}
    for elevation, df in datasets.items():
        print(f"\n{elevation.upper()} ELEVATION:")
        print(f"Total samples: {len(df)}")
        
        # Multiclass Danger level distribution
        multiclass_distribution = df['danger_level'].value_counts().sort_index()
        print("Multiclass Danger Level Distribution:")
        printDistributions(multiclass_distribution)
        
        # Binary danger level distribution
        binary_target = (df['danger_level'] >= 3).astype(int) # 0 = safe (levels 1-2), 1 = dangerous (levels 3-4)
        binary_distribution = binary_target.value_counts().sort_index()
        print("Binary Danger Level Distribution (0=Safe, 1=Dangerous):")
        printDistributions(binary_distribution)    

        results[elevation] = { # store results for plotting
            'total_samples': len(df),
            'multiclass_dist': multiclass_distribution,
            'binary_dist': binary_distribution
        }
    return results

def createClassDistributionPlots(results):
    """Create visualization plots for class distributions of specific elevations and combined multi elevation dataset."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 10)) # 2 rows (multiclass, binary), 4 columns (elevations)

    # Multiclass distributions
    for i, (elevation, data) in enumerate(results.items()):
        ax = axes[0, i]
        danger_dist = data['multiclass_dist']
        
        bars = ax.bar(danger_dist.index, danger_dist.values, 
                     color=['green', 'yellow', 'orange', 'red'][:len(danger_dist)])
        ax.set_title(f'{elevation.title()} Elevation\nDanger Levels')
        ax.set_xlabel('Danger Level')
        ax.set_ylabel('Count')
        
        # Set same y-axis for single elevations
        if elevation != 'multi_elevation':
            ax.set_ylim(0, 400)
        
        # Add percentages
        total = data['total_samples']
        for bar, count in zip(bars, danger_dist.values):
            pct = (count / total) * 100
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                   f'{pct:.1f}%', ha='center', va='bottom', fontsize=9)
    
    # Binary distributions  
    for i, (elevation, data) in enumerate(results.items()):
        ax = axes[1, i]
        binary_dist = data['binary_dist']
        
        labels = ['Safe', 'Dangerous']
        colors = ['darkgreen', 'darkred']
        bars = ax.bar(labels, binary_dist.values, color=colors)
        ax.set_title(f'{elevation.title()} Elevation\nBinary Classification')
        ax.set_ylabel('Count')
        
        # Set same y-axis for single elevations
        if elevation != 'multi_elevation':
            ax.set_ylim(0, 650)
        
        # Add percentages
        total = data['total_samples']
        for bar, count in zip(bars, binary_dist.values):
            pct = (count / total) * 100
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                   f'{pct:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('../plots/class_distribution_by_elevation.png', dpi=300, bbox_inches='tight')    
    plt.show()

# Load datasets
datasets = loadDatasets()
    
# Analyze class distributions
results = analyzeClassDistributions(datasets)
    
# Plot class distribution histograms for each elevation and multi elevation
createClassDistributionPlots(results)
