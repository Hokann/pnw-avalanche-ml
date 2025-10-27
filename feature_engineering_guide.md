# Avalanche Prediction Feature Engineering Guide

## Overview
This document describes the feature engineering process for avalanche prediction using SNTL (Snow Telemetry) weather station data. The features are designed to capture the key meteorological and snowpack conditions that influence avalanche danger ratings.

## Raw SNTL Features
The following raw measurements are available from SNTL stations:

| Feature | Description | Units | Importance |
|---------|-------------|--------|------------|
| `WTEQ.I-1` | Snow Water Equivalent | inches | Total water content in snowpack |
| `PREC.I-1` | Precipitation | inches | Daily precipitation accumulation |
| `TOBS.I-1` | Observed Temperature | °C | Current temperature conditions |
| `TMAX.D-1` | Maximum Daily Temperature | °C | Daily temperature peak |
| `TMIN.D-1` | Minimum Daily Temperature | °C | Daily temperature minimum |
| `TAVG.D-1` | Average Daily Temperature | °C | Mean daily temperature |
| `SNWD.I-1` | Snow Depth | inches | Physical depth of snowpack |

## Derived Features

### 1. Temperature Range
**Formula:** `temp_range = TMAX.D-1 - TMIN.D-1`

**Importance:** Large temperature ranges indicate unstable conditions that can lead to:
- Rapid snowpack metamorphism
- Freeze-thaw cycles that create weak layers
- Surface instability from heating

### 2. Snow Density
**Formula:** `snow_density = WTEQ.I-1 / (SNWD.I-1 + 0.01)`

**Importance:** Snow density indicates:
- Snowpack consolidation state
- Load on underlying weak layers
- Wind loading effects (higher density = wind-packed snow)
- Settlement vs new snow accumulation

### 3. Rain-on-Snow Events
**Formula:** `rain_on_snow = (TOBS.I-1 > 0) AND (PREC.I-1 > 0)`

**Importance:** Rain-on-snow is a critical avalanche trigger because:
- Adds immediate load to snowpack
- Penetrates and weakens snow layers
- Creates lubrication on sliding surfaces
- Often causes rapid avalanche cycles

### 4. Freezing Point Indicator
**Formula:** `is_freezing = (TOBS.I-1 <= 0)`

**Importance:** Freezing conditions affect:
- Snowpack stability (frozen = more stable)
- Surface conditions for travel
- Timing of wet avalanche cycles

## Time-Lagged Features

### Moving Averages (3-day and 7-day)
**Formulas:**
```
temp_3day_avg = rolling_mean(temperature, window=3)
temp_7day_avg = rolling_mean(temperature, window=7)
precip_3day_avg = rolling_mean(precipitation, window=3)
precip_7day_avg = rolling_mean(precipitation, window=7)
```

**Importance:** Moving averages capture:
- **3-day averages:** Recent weather trends affecting current snowpack
- **7-day averages:** Longer-term patterns and storm cycles
- Smoothed signals that reduce noise in daily measurements
- Context for current conditions relative to recent patterns

### Precipitation Totals
**Formulas:**
```
precip_3day_total = sum(PREC.I-1, window=3)
precip_7day_total = sum(PREC.I-1, window=7)
```

**Importance:** Precipitation accumulations are key for:
- **Loading:** Total new snow load on weak layers
- **Storm totals:** Critical thresholds for avalanche activity
- **3-day totals:** Recent storm impact
- **7-day totals:** Multi-storm cycles and cumulative loading

## Change Indicators

### Snow Water Equivalent Change
**Formula:** `swe_change_1day = WTEQ.I-1(today) - WTEQ.I-1(yesterday)`

**Importance:** Daily SWE change indicates:
- **Positive change:** New snow accumulation
- **Negative change:** Snowpack settlement, sublimation, or melt
- **Rate of loading:** How quickly new snow is accumulating

### Snow Depth Change
**Formula:** `snow_depth_change_1day = SNWD.I-1(today) - SNWD.I-1(yesterday)`

**Importance:** Depth change shows:
- **New snow depth:** Fresh snow accumulation
- **Settlement rates:** Snowpack consolidation
- **Wind effects:** Scouring vs deposition

### Temperature Trend
**Formula:** `temp_trend_3day = TAVG.D-1(today) - TAVG.D-1(3_days_ago)`

**Importance:** Temperature trends reveal:
- **Warming trends:** Increased wet avalanche risk
- **Cooling trends:** Snowpack strengthening
- **Rate of change:** Rapid changes = instability

## Feature Engineering Implementation

### Python Code Example
```python
import pandas as pd
import numpy as np

def engineer_features(weather_df):
    """
    Engineer avalanche prediction features from SNTL weather data
    """
    df = weather_df.copy()
    
    # Derived features
    df['temp_range'] = df['TMAX.D-1 (degC)'] - df['TMIN.D-1 (degC)']
    df['snow_density'] = df['WTEQ.I-1 (in)'] / (df['SNWD.I-1 (in)'] + 0.01)
    df['rain_on_snow'] = ((df['TOBS.I-1 (degC)'] > 0) & 
                          (df['PREC.I-1 (in)'] > 0)).astype(int)
    df['is_freezing'] = (df['TOBS.I-1 (degC)'] <= 0).astype(int)
    
    # Time-lagged features
    temp_cols = ['TMAX.D-1 (degC)', 'TMIN.D-1 (degC)', 'TAVG.D-1 (degC)']
    for col in temp_cols + ['PREC.I-1 (in)']:
        df[f'{col}_3day_avg'] = df[col].rolling(window=3, min_periods=1).mean()
        df[f'{col}_7day_avg'] = df[col].rolling(window=7, min_periods=1).mean()
    
    # Precipitation totals
    df['precip_3day_total'] = df['PREC.I-1 (in)'].rolling(window=3, min_periods=1).sum()
    df['precip_7day_total'] = df['PREC.I-1 (in)'].rolling(window=7, min_periods=1).sum()
    
    # Change indicators
    df['swe_change_1day'] = df['WTEQ.I-1 (in)'].diff().fillna(0)
    df['snow_depth_change_1day'] = df['SNWD.I-1 (in)'].diff().fillna(0)
    df['temp_trend_3day'] = df['TAVG.D-1 (degC)'].diff(3).fillna(0)
    
    return df
```

## Time Alignment for Training Data

### Critical: 1-Day Lag Relationship
**Alignment:** Weather data from day X → Avalanche forecast for day X+1

**Why this matters:**
- **Realistic prediction:** Uses past weather to predict future conditions
- **Operational relevance:** Matches how forecasters actually work
- **Prevents data leakage:** Avoids using future information to predict the past

### Implementation
```python
# For each forecast on date F
weather_date = forecast_date - timedelta(days=1)
# Use weather_date features to predict forecast_date danger level
```

## Feature Importance Rankings

Based on avalanche forecasting literature and domain knowledge:

### High Importance
1. **Recent precipitation totals** (3-day, 7-day)
2. **Rain-on-snow events**
3. **Temperature trends** (warming = wet avalanche risk)
4. **New snow loading** (SWE change)

### Medium Importance
1. **Snow density** (wind loading, consolidation)
2. **Temperature range** (freeze-thaw cycles)
3. **Moving averages** (trend context)

### Supporting Features
1. **Freezing indicators** (timing of cycles)
2. **Snow depth changes** (settlement vs accumulation)

## Validation and Quality Checks

### Data Quality
- Check for missing values in rolling calculations
- Validate that SWE and snow depth are non-negative
- Ensure temperature ranges are physically reasonable

### Feature Correlation
- Monitor correlation between related features (e.g., temp averages)
- Check for multicollinearity in model training
- Consider feature selection based on importance scores

## Extension Opportunities

### Additional Features to Consider
1. **Degree-day calculations** (accumulated temperature above/below thresholds)
2. **Wet bulb temperature** (rain-snow transition)
3. **Wind proxy variables** (temperature + precipitation patterns)
4. **Snowpack age indicators** (days since last significant snowfall)
5. **Seasonal timing features** (early vs late season patterns)

### Multi-Station Features
- **Elevation gradients** (temperature/precipitation lapse rates)
- **Station-to-station differences** (spatial patterns)
- **Upslope vs valley measurements**

This feature engineering approach provides a comprehensive foundation for avalanche prediction while maintaining interpretability and operational relevance.