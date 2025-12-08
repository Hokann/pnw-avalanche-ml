#!/usr/bin/env python3
"""
Create Multi-Elevation Dataset - No Duplicates
One row per day with danger levels for all 3 elevations
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_multi_elevation_dataset():
    """Create single dataset with all elevation forecasts as separate columns"""
    
    # Load the three elevation datasets
    datasets = {
        'lower': pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_lower_training.csv'),
        'middle': pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_middle_training.csv'),
        'upper': pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_upper_training2.csv')
    }
    
    # Convert forecast_date to datetime for all datasets
    for elevation, df in datasets.items():
        df['forecast_date'] = pd.to_datetime(df['forecast_date'])
        print(f"{elevation}: {len(df)} samples, date range {df['forecast_date'].min()} to {df['forecast_date'].max()}")
    
    # Start with lower elevation as base (has weather features)
    base_df = datasets['lower'].copy()
    
    # Add danger levels from other elevations
    for elevation in ['middle', 'upper']:
        # Merge on forecast_date
        elevation_df = datasets[elevation][['forecast_date', 'danger_level_lower']].copy()
        elevation_df = elevation_df.rename(columns={'danger_level_lower': f'danger_level_{elevation}'})
        
        base_df = base_df.merge(elevation_df, on='forecast_date', how='inner')
        print(f"After merging {elevation}: {len(base_df)} samples")
    
    # Rename the original danger column for clarity
    base_df = base_df.rename(columns={'danger_level_lower': 'danger_level_lower'})
    
    # Create binary danger columns
    for elevation in ['lower', 'middle', 'upper']:
        col_name = f'danger_level_{elevation}' if elevation != 'lower' else 'danger_level_lower'
        base_df[f'binary_danger_{elevation}'] = (base_df[col_name] >= 3).astype(int)
    
    print(f"\nFinal dataset: {len(base_df)} unique days")
    print("Columns:", [col for col in base_df.columns if 'danger' in col])
    
    return base_df

def main():
    print("CREATING MULTI-ELEVATION DATASET (NO DUPLICATES)")
    print("="*60)
    
    # Create the dataset
    multi_df = create_multi_elevation_dataset()
    
    # Save the dataset
    output_file = '/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_multi_elevation_training.csv'
    multi_df.to_csv(output_file, index=False)
    
    print(f"\nDataset saved to: {output_file}")
    
    # Show sample and statistics
    print("\nSample of target columns:")
    target_cols = ['danger_level_lower', 'danger_level_middle', 'danger_level_upper']
    print(multi_df[target_cols].head())
    
    print("\nClass distributions by elevation:")
    for col in target_cols:
        dist = multi_df[col].value_counts().sort_index()
        print(f"{col}: {dist.to_dict()}")
    
    print(f"\nTotal unique days: {len(multi_df)}")
    print(f"Weather features: {len([col for col in multi_df.columns if col.startswith('weather_')])}")

if __name__ == "__main__":
    main()