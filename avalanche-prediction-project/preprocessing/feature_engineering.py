import pandas as pd
import numpy as np
from pathlib import Path
import os

def createFeatures(df):
    """
    Create engineered weather features and temporal features.
    """
    df = df.copy()
    
    # new weather features
    df['temp_range'] = df['Max_Temp (degC)'] - df['Min_Temp (degC)'] # Temperature Range
    df['snow_density'] = np.where( # snow density = SWE / snow depth
        df['Snow_Depth (in)'] > 0,
        df['Snow_Water_Equiv (in)'] / df['Snow_Depth (in)'],
        0.0
    )
    df['swe_change_24h'] = df['Snow_Water_Equiv (in)'].diff(periods=1) # SWE Change 24h
    df['precip_change_24h'] = df['Precipitation_Accumulation (in)'].diff(periods=1)# Precipitation Change 24

    # new temporal features, could be useful to capture seasonal patterns
    df['forecast_date'] = pd.to_datetime(df['forecast_date'])
    df['month'] = df['forecast_date'].dt.month
    df['day_of_year'] = df['forecast_date'].dt.dayofyear
    df['week_of_year'] = df['forecast_date'].dt.isocalendar().week.astype(int)

    return df

def addFeatures(input_file, output_file):
    """
    Apply feature engineering to a dataset and save it to a new file.
    """
    print(f"Applying feature engineering to: {input_file}")
    
    df = pd.read_csv(input_file)
    df_engineered = createFeatures(df)
    df_engineered.to_csv(output_file, index=False)
    print(f"Saved enriched dataset to: {output_file}")
    
    return df_engineered


datasets = [
        'northcascades_lower_training.csv',
        'northcascades_middle_training.csv', 
        'northcascades_upper_training.csv'
    ]
    
script_dir = Path(__file__).parent
source_dir = script_dir.parent / 'data' / 'datasets'
output_dir = script_dir.parent / 'data' / 'enriched_datasets'

# Create the output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# create new datasets with engineered features
for dataset in datasets:
    input_path = source_dir / dataset
    output_path = output_dir / dataset.replace('.csv', '_enriched.csv')
    addFeatures(input_path, output_path)