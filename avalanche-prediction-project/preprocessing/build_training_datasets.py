import pandas as pd
import numpy as np
import json
from datetime import timedelta

def loadForecastDangerLevels():
    """
    Loads avalanche danger level forecasts (1 per elevation, so 3 per forecast with lower, middle, upper elevations) from raw forecast data. Filters for West Slopes North zone.
    Returns a dataframe with forecast date, zone ID, elevation, and danger level.
    """
    # load full forecast data
    try:
        df = pd.read_csv('../data/raw/forecast_data_2020_2025.csv')
    except FileNotFoundError:
        print(f"Error: Could not find ../data/raw/forecast_data_2020_2025.csv")
        return None
    
    danger_data = []
    for _, row in df.iterrows(): # iterate through each forecast record
        try:
            danger_dict = json.loads(row['avalanche_danger'].replace("'", '"')) # get JSON dict of danger levels for elevations
            # For each elevation, get danger level and append to list
            for elev in ['lower', 'middle', 'upper']:
                danger_level = danger_dict.get(elev)
                if danger_level is not None: # continue only if danger level exists
                    danger_data.append({
                        'forecast_date': pd.to_datetime(row['start_date']).date(), # convert to date just to be safe
                        'forecast_zone_id': row['forecast_zone_id'],
                        'elevation': elev,
                        'danger_level': int(danger_level)
                    })
        except (json.JSONDecodeError, ValueError, KeyError):
            continue
            
    danger_forecasts = pd.DataFrame(danger_data)
    
    # Filter for only the West Slopes North zone (North Cascades)
    zone_id = '{4}'
    north_cascades_danger_forecasts = danger_forecasts[danger_forecasts['forecast_zone_id'] == zone_id].copy()
    print(f"Loaded and filtered {len(north_cascades_danger_forecasts)} West Slopes North forecast records.")

    return north_cascades_danger_forecasts


def loadWeatherData(station_file):
    """
    Loads weather data from a specified station file. Returns a dataframe with relevant and renamed weather features.
    """
    df = pd.read_csv(station_file)
    df['weather_date'] = pd.to_datetime(df['Date']).dt.date # convert to date format just to be safe
    
    # rename columns for clarity
    mapping = {
        'WTEQ.I-1 (in)': 'Snow_Water_Equiv (in)', # amount of water in snowpack
        'PREC.I-1 (in)': 'Precipitation_Accumulation (in)', # precipitation accumulation since start of water year (Oct 1)
        'TOBS.I-1 (degC)': 'Observed_Temp (degC)',
        'TMAX.D-1 (degC)': 'Max_Temp (degC)',
        'TMIN.D-1 (degC)': 'Min_Temp (degC)',
        'TAVG.D-1 (degC)': 'Avg_Temp (degC)',
        'SNWD.I-1 (in)': 'Snow_Depth (in)' # depth of snow on ground
    }
    df = df.rename(columns=mapping)
    
    
    weather_columns = ['weather_date'] + list(mapping.values())
    df = df[weather_columns].copy() # keep only relevant columns (weather date + renamed features)
    df = df.dropna(subset=weather_columns[1:]) # drop rows with missing weather data
    return df


def cleanWeatherData(df):
    """
    Cleans weather data by removing outlier, incorrect values, and duplicate entries.
    """
    weather_data_columns = [col for col in df.columns if col != 'weather_date'] # select weather data columns

    # Identify rows with outlier or incorrect values and remove them
    outlier_or_incorrect_conditions = (
        (df[weather_data_columns] < -50) |
        (df[weather_data_columns] > 1000) |
        (df[weather_data_columns] == -99) | (df[weather_data_columns] == -999) |
        (df[weather_data_columns] == 9999)
    )
    invalid_rows = outlier_or_incorrect_conditions.any(axis=1)  # if any condition is True in a row, we need to delete it

    df.drop_duplicates(subset=['weather_date'], keep='first', inplace=True) # remove duplicate entries
    
    return df[~invalid_rows].copy() # keep only valid rows


def matchDangerForecastWithWeather(forecast_df, weather_df, elevation):
    """
    Matches forecasts for a specific elevation with weather data from the day before. 
    Simulates how forecasters use previous weather data to inform their danger level forecasts.
    """    
    elevation_forecasts = forecast_df[forecast_df['elevation'] == elevation] # take only forecasts for the specified elevation
    
    matched_data = []
    weather_df_filled = weather_df.fillna(0) # fill missing weather data with 0 for matching
    
    for _, forecast_row in elevation_forecasts.iterrows(): # iterate through each forecast record and match with weather data
        forecast_date = forecast_row['forecast_date']
        danger_level = forecast_row['danger_level']
        weather_date = forecast_date - timedelta(days=1) # weather data available is from day BEFORE forecast!
        weather_match = weather_df_filled[weather_df_filled['weather_date'] == weather_date]
        
        if not weather_match.empty:
            weather_data_row = weather_match.iloc[0].to_dict() # get the first matching weather data row
            final_row = { # combine forecast and weather data into one row
                'forecast_date': forecast_date,
                'danger_level': danger_level,
                **weather_data_row # add weather data columns
            }
            matched_data.append(final_row) # add final row to list
            
    matched_df = pd.DataFrame(matched_data)
    print(f"Successfully matched {len(matched_df)} pairs for {elevation} elevation.")
    return matched_df


def main():
    """
    Main function to build training datasets for North Cascades at lower, middle, and upper elevations.
    """

    # 1. Load all danger levels for North Cascades from forecast data
    danger_forecasts = loadForecastDangerLevels()
    
    combined_data = [] # to hold data for combined dataset
    # 2. For each elevation, load weather data, clean it, match with forecasts, and save as a training dataset
    stations = {
        'lower': '../data/raw/wellscreek_lower.csv',
        'middle': '../data/raw/mfnooksack_middle.csv',
        'upper': '../data/raw/hartspass_upper.csv'
    }
    for elevation, station_file in stations.items():

        weather_df = loadWeatherData(station_file)
        weather_df = cleanWeatherData(weather_df)
        
        training_dataset = matchDangerForecastWithWeather(danger_forecasts, weather_df, elevation)
            
        training_dataset = training_dataset[training_dataset['danger_level'].between(1, 4)] # exclude extremely rare (less than 0.1%) level 5 danger level
        
        # Save the training dataset to CSV
        output_file = f'../data/datasets/northcascades_{elevation}_training.csv'
        training_dataset.to_csv(output_file, index=False)        
        
        # append dataset to combined data
        combined_data.append(training_dataset.assign(elevation=elevation)) # add elevation as a feature for combined dataset.

        print(f"\nDataset for {elevation} saved to: {output_file}")
        print(f"  Total samples: {len(training_dataset)}")

    # Create a combined dataset with all elevations, using elevation as a feature
    combined_df = pd.concat(combined_data, ignore_index=True)
    # categorical encoding for elevation, 0 = lower, 1 = middle, 2 = upper
    elevation_mapping = {'lower': 0, 'middle': 1, 'upper': 2}
    combined_df['elevation'] = combined_df['elevation'].map(elevation_mapping)
    combined_output_file = '../data/datasets/northcascades_multi_elevation_training.csv'
    combined_df.to_csv(combined_output_file, index=False)
    print(f"\nCombined dataset of {len(combined_df)} samples saved to: {combined_output_file}")

if __name__ == "__main__":
    main()