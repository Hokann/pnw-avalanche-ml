#!/usr/bin/env python3
"""
Create West Slopes North Training Dataset
Matches mfnooksack_lower.csv weather data with westslopesnorth_2020_2025.csv forecasts
Applies same feature engineering as baker_lower_2020_2021_training.csv
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_forecast_data(forecast_zone='westslopesnorth', elevation='lower'):
    """Load forecast data for specified zone and elevation"""
    df = pd.read_csv(f'/Users/hokangillot/dev/pnw-avalanche-ml/data/{forecast_zone}/{forecast_zone}_2020_2025.csv')
    
    # Convert start_date to datetime
    df['start_date'] = pd.to_datetime(df['start_date'])
    df['forecast_date'] = df['start_date'].dt.date
    
    # Parse avalanche_danger JSON
    def parse_danger(danger_str):
        try:
            danger_dict = json.loads(danger_str.replace("'", '"'))
            return danger_dict.get(elevation, None)
        except:
            return None
    
    df['danger_level'] = df['avalanche_danger'].apply(parse_danger)
    
    # Filter out rows without danger level
    df = df.dropna(subset=['danger_level'])
    
    # Keep only relevant columns
    forecast_df = df[['forecast_date', 'danger_level']].copy()
    
    print(f"Loaded {len(forecast_df)} forecast records")
    print(f"Date range: {forecast_df['forecast_date'].min()} to {forecast_df['forecast_date'].max()}")
    print(f"Danger level distribution: {forecast_df['danger_level'].value_counts().sort_index().to_dict()}")
    
    return forecast_df

def load_weather_data(station_file):
    """Load weather data from specified station file"""
    df = pd.read_csv(station_file)
    
    # Convert Date to datetime and then to date
    df['Date'] = pd.to_datetime(df['Date'])
    df['weather_date'] = df['Date'].dt.date
    
    # Rename columns to match expected format (add weather_ prefix)
    column_mapping = {
        'WTEQ.I-1 (in)': 'weather_WTEQ.I-1 (in)',
        'PREC.I-1 (in)': 'weather_PREC.I-1 (in)',
        'TOBS.I-1 (degC)': 'weather_TOBS.I-1 (degC)',
        'TMAX.D-1 (degC)': 'weather_TMAX.D-1 (degC)',
        'TMIN.D-1 (degC)': 'weather_TMIN.D-1 (degC)',
        'TAVG.D-1 (degC)': 'weather_TAVG.D-1 (degC)',
        'SNWD.I-1 (in)': 'weather_SNWD.I-1 (in)'
    }
    
    df = df.rename(columns=column_mapping)
    
    # Keep only relevant columns
    weather_cols = ['weather_date'] + list(column_mapping.values())
    df = df[weather_cols].copy()
    
    # Remove any rows with missing core weather data
    core_cols = [col for col in column_mapping.values()]
    df = df.dropna(subset=core_cols)
    
    print(f"Loaded {len(df)} weather records")
    print(f"Date range: {df['weather_date'].min()} to {df['weather_date'].max()}")
    
    return df

def engineer_features(df):
    """Apply same feature engineering as baker_lower_2020_2021_training.csv"""
    print("Engineering features...")
    
    # Sort by date to ensure proper rolling calculations
    df = df.sort_values('weather_date').reset_index(drop=True)
    
    # Basic derived features
    df['weather_temp_range'] = df['weather_TMAX.D-1 (degC)'] - df['weather_TMIN.D-1 (degC)']
    
    # Snow density (SWE / Snow Depth, handle division by zero)
    df['weather_snow_density'] = np.where(
        df['weather_SNWD.I-1 (in)'] > 0,
        df['weather_WTEQ.I-1 (in)'] / df['weather_SNWD.I-1 (in)'],
        0
    )
    
    # Rain on snow detection (precipitation when temp > 0)
    df['weather_rain_on_snow'] = ((df['weather_PREC.I-1 (in)'] > 0) & 
                                 (df['weather_TAVG.D-1 (degC)'] > 0)).astype(int)
    
    # Freezing conditions
    df['weather_is_freezing'] = (df['weather_TAVG.D-1 (degC)'] <= 0).astype(int)
    
    # Rolling averages for temperature (3-day and 7-day)
    for temp_col in ['weather_TMAX.D-1 (degC)', 'weather_TMIN.D-1 (degC)', 'weather_TAVG.D-1 (degC)']:
        df[f'{temp_col}_3day_avg'] = df[temp_col].rolling(window=3, min_periods=1).mean()
        df[f'{temp_col}_7day_avg'] = df[temp_col].rolling(window=7, min_periods=1).mean()
    
    # Rolling averages for precipitation
    df['weather_PREC.I-1 (in)_3day_avg'] = df['weather_PREC.I-1 (in)'].rolling(window=3, min_periods=1).mean()
    df['weather_PREC.I-1 (in)_7day_avg'] = df['weather_PREC.I-1 (in)'].rolling(window=7, min_periods=1).mean()
    
    # Precipitation totals (cumulative sums over periods)
    df['weather_precip_3day_total'] = df['weather_PREC.I-1 (in)'].rolling(window=3, min_periods=1).sum()
    df['weather_precip_7day_total'] = df['weather_PREC.I-1 (in)'].rolling(window=7, min_periods=1).sum()
    
    # Changes from previous day
    df['weather_swe_change_1day'] = df['weather_WTEQ.I-1 (in)'].diff()
    df['weather_snow_depth_change_1day'] = df['weather_SNWD.I-1 (in)'].diff()
    
    # Temperature trend (3-day slope)
    df['weather_temp_trend_3day'] = df['weather_TAVG.D-1 (degC)'].rolling(window=3, min_periods=2).apply(
        lambda x: np.polyfit(range(len(x)), x, 1)[0] if len(x) >= 2 else 0, raw=False
    )
    
    # Fill NaN values from rolling calculations with 0
    df = df.fillna(0)
    
    print(f"Feature engineering complete. Total features: {len([col for col in df.columns if col.startswith('weather_')])}")
    
    return df

def match_forecast_weather(forecast_df, weather_df):
    """Match forecast dates with weather data from the day before"""
    print("Matching forecasts with weather data...")
    
    matched_data = []
    
    for _, forecast_row in forecast_df.iterrows():
        forecast_date = forecast_row['forecast_date']
        danger_level = forecast_row['danger_level']
        
        # Weather data should be from the day before the forecast
        weather_date = forecast_date - timedelta(days=1)
        
        # Find matching weather data
        weather_match = weather_df[weather_df['weather_date'] == weather_date]
        
        if not weather_match.empty:
            # Take the first match (should be only one)
            weather_data = weather_match.iloc[0].to_dict()
            
            # Combine forecast and weather data
            combined_row = {
                'forecast_date': forecast_date,
                'weather_date': weather_date,
                'danger_level_lower': danger_level
            }
            
            # Add all weather features
            for col, value in weather_data.items():
                if col.startswith('weather_'):
                    combined_row[col] = value
            
            matched_data.append(combined_row)
    
    matched_df = pd.DataFrame(matched_data)
    
    print(f"Successfully matched {len(matched_df)} forecast-weather pairs")
    print(f"Date range: {matched_df['forecast_date'].min()} to {matched_df['forecast_date'].max()}")
    
    return matched_df

def validate_features(df, reference_file):
    """Validate that we have the same features as the reference dataset"""
    print("Validating features against reference dataset...")
    
    # Load reference dataset to check feature names
    ref_df = pd.read_csv(reference_file)
    ref_features = [col for col in ref_df.columns if col.startswith('weather_')]
    current_features = [col for col in df.columns if col.startswith('weather_')]
    
    print(f"Reference features: {len(ref_features)}")
    print(f"Current features: {len(current_features)}")
    
    # Check for missing features
    missing_features = set(ref_features) - set(current_features)
    extra_features = set(current_features) - set(ref_features)
    
    if missing_features:
        print(f"Missing features: {missing_features}")
    
    if extra_features:
        print(f"Extra features: {extra_features}")
    
    if not missing_features and not extra_features:
        print("✓ Feature set matches reference dataset perfectly!")
    
    return missing_features, extra_features

def clean_weather_data(df):
    """Clean bad weather data (sentinel values like -99, -999)"""
    print("Cleaning bad weather data...")
    
    # Define numeric weather columns only (exclude dates)
    weather_cols = [col for col in df.columns if col.startswith('weather_') and col != 'weather_date']
    numeric_weather_cols = df[weather_cols].select_dtypes(include=[np.number]).columns.tolist()
    
    if not numeric_weather_cols:
        print("No numeric weather columns found for cleaning")
        return df
    
    # Check for sentinel values
    bad_value_conditions = (
        (df[numeric_weather_cols] < -50) |  # Common sentinel values
        (df[numeric_weather_cols] > 1000) |  # Unrealistic high values
        (df[numeric_weather_cols] == -99) |
        (df[numeric_weather_cols] == -999) |
        (df[numeric_weather_cols] == 9999)
    )
    
    # Count bad values
    bad_rows = bad_value_conditions.any(axis=1)
    bad_count = bad_rows.sum()
    
    if bad_count > 0:
        print(f"Found {bad_count} rows with bad weather data")
        print("Bad value examples:")
        for col in numeric_weather_cols:
            bad_vals = df[bad_value_conditions[col]][col].unique()
            if len(bad_vals) > 0:
                print(f"  {col}: {bad_vals[:5]}...")  # Show first 5 bad values
        
        # Remove bad rows
        df_clean = df[~bad_rows].copy()
        print(f"Removed {bad_count} rows, {len(df_clean)} rows remaining")
        return df_clean
    else:
        print("No bad weather data found")
        return df

def main(forecast_zone='westslopesnorth', elevation='middle', station_file=None):
    """Main data creation pipeline"""
    print("="*80)
    print(f"CREATING {forecast_zone.upper()} {elevation.upper()} TRAINING DATASET")
    print("="*80)
    
    # Default station file if not provided
    if station_file is None:
        station_file = f'/Users/hokangillot/dev/pnw-avalanche-ml/data/{forecast_zone}/mfnooksack_{elevation}.csv'
    
    print(f"Forecast zone: {forecast_zone}")
    print(f"Elevation: {elevation}")
    print(f"Weather station: {station_file}")
    
    # Load forecast data
    print("\n1. Loading forecast data...")
    forecast_df = load_forecast_data(forecast_zone, elevation)
    
    # Load weather data
    print("\n2. Loading weather data...")
    weather_df = load_weather_data(station_file)
    
    # Clean weather data
    print("\n3. Cleaning weather data...")
    weather_df = clean_weather_data(weather_df)
    
    # Engineer weather features
    print("\n4. Engineering weather features...")
    weather_df = engineer_features(weather_df)
    
    # Match forecasts with weather
    print("\n5. Matching forecasts with weather data...")
    training_df = match_forecast_weather(forecast_df, weather_df)
    
    if training_df.empty:
        print("ERROR: No matching data found!")
        return
    
    # Validate features
    print("\n6. Validating features...")
    reference_file = '/Users/hokangillot/dev/pnw-avalanche-ml/data/baker_lower_2020_2021_training.csv'
    missing_features, extra_features = validate_features(training_df, reference_file)
    
    # Save the dataset
    output_file = f'/Users/hokangillot/dev/pnw-avalanche-ml/data/{forecast_zone}_{elevation}_training.csv'
    training_df.to_csv(output_file, index=False)
    
    print(f"\n7. Dataset saved to: {output_file}")
    
    # Final summary
    print("\n" + "="*80)
    print("DATASET SUMMARY")
    print("="*80)
    print(f"Total samples: {len(training_df)}")
    print(f"Date range: {training_df['forecast_date'].min()} to {training_df['forecast_date'].max()}")
    print(f"Features: {len([col for col in training_df.columns if col.startswith('weather_')])}")
    
    # Class distribution
    danger_dist = training_df['danger_level_lower'].value_counts().sort_index()
    print(f"Danger level distribution:")
    for level, count in danger_dist.items():
        percentage = (count / len(training_df)) * 100
        print(f"  Level {level}: {count} samples ({percentage:.1f}%)")
    
    # Data quality check
    missing_data = training_df.isnull().sum().sum()
    print(f"Missing data points: {missing_data}")
    
    if missing_data == 0:
        print("✓ No missing data - dataset is ready for modeling!")
    
    print("="*80)

if __name__ == "__main__":
    # Example usage:
    # main('westslopesnorth', 'lower', '/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth/mfnooksack_lower.csv')
    # main('westslopesnorth', 'middle', '/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth/wellscreek_middle.csv') 
     main('westslopesnorth', 'upper', '/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth/hartspass_upper.csv')
    
    #main()