"""
Data loading utilities
"""

import pandas as pd

def loadDataset(file_path='data/enriched_datasets/northcascades_upper_training_enriched.csv'):
    """ For this project, we focus on the upper elevation dataset of the North Cascades, as it has the most dangerous avalanche conditions."""
    df = pd.read_csv(file_path)
    
    # All 14 enriched features (7 original + 7 engineered)
    features = [
        'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
        'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)',
        'temp_range', 'snow_density', 'swe_change_24h', 'precip_change_24h',
        'month', 'day_of_year', 'week_of_year'
    ]
    
    # create binary and multiclass target columns
    df['binary_target'] = (df['danger_level'] >= 3).astype(int)  # Safe (1-2) vs Dangerous (3-4)
    df['multiclass_target'] = df['danger_level'] - 1  # Convert 1-4 to 0-3 for XGBoost
    multiclass_target = 'multiclass_target'  # 0-3 levels (0=Low, 1=Moderate, 2=Considerable, 3=High)
    binary_target = 'binary_target'
    
    return df, features, binary_target, multiclass_target

def prepareData(df, features, target):
    
    X = df[features].copy()
    y = df[target].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Remove rows with missing targets
    mask = y.notna()
    X = X[mask]
    y = y[mask]
    
    return X, y