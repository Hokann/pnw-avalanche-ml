# Project 

Goal: predict avalanche danger level (low (1), moderate (2), considerable (3), high (4), extreme (5) (very rare)) for:
- zone (if using multiple zones)
- elevation (lower, middle, upper)
- day

Given / based on: previous day's weather data.

Challenge: matching weather station with avalanche pred. We need elevation of station to match avalanche forecast elevation range.


## Avalanche forecast data

## Weather data
SNOTEL has (for day by day): 
- SWE
- Snow Depth
- Precipitation (accumulated since start of water year (oct 1st))
- Temp (observed, min, max, avg)

These features seem to be present for all SNOTEL stations. Seems like NOAA also has this same data.


## NWAC Avalanche data

Scrape: https://nwac.us/avalanche-forecast/#/archive/forecast 

API (need permission): https://api.avalanche.org/
    - contact: https://avalanche.org/about/#contact 
Project that's managed to use NWAC data: https://www.skithebackcountry.com/

NWAC weather data site : https://data.nwac.us/ 

SNOTEL station data: https://wcc.sc.egov.usda.gov/nwcc/site?sitenum=672 

Missing other data like humidity, wind. Would like to test correlation for better feature choice

### Feature engineering possibilities
- time lagged variables, 48h, 72h 
- differences, averages

## Steven’s Pass forecast 

### IDs for 2024-2025 season (139 total):
155542
…
165073
165161
165225
165304
165390
165472
165574
165663
165754
165835
165910
165980
166064
166161
166231
166313
166374
166431
166509
166581
166670

### Total forecasts
2024-2025 season: 139
2023-2024 season: 137
2022-2023 season: 145
2021-2022 season: 142
2020-2021 season: 152




## test run
➜  pnw-avalanche-ml git:(main) ✗ /Users/hokangillot/miniconda3/bin/python /Users/hokangillot/dev/pnw-avalanche-ml/rf_classifier_test.py
Dataset shape after filtering: (147, 27)
Danger level distribution:
1    60
2    57
3    30
Name: danger_level_lower, dtype: int64

==================================================
Training Random Forest
==================================================

Classification Report:
              precision    recall  f1-score   support

           1       0.53      0.67      0.59        12
           2       0.30      0.25      0.27        12
           3       0.60      0.50      0.55         6

    accuracy                           0.47        30
   macro avg       0.48      0.47      0.47        30
weighted avg       0.45      0.47      0.46        30


Confusion Matrix:
[[8 4 0]
 [7 3 2]
 [0 3 3]]

Accuracy: 0.467

Top 10 Most Important Features (Random Forest):
                             feature  importance
11  weather_TMAX.D-1 (degC)_3day_avg    0.065868
21           weather_swe_change_1day    0.064223
7                 weather_temp_range    0.061328
20         weather_precip_7day_total    0.058348
12  weather_TMAX.D-1 (degC)_7day_avg    0.052912
8               weather_snow_density    0.050503
0              weather_WTEQ.I-1 (in)    0.046158
19         weather_precip_3day_total    0.045575
17    weather_PREC.I-1 (in)_3day_avg    0.044934
5            weather_TAVG.D-1 (degC)    0.044776

==================================================
Training XGBoost
==================================================

Classification Report:
              precision    recall  f1-score   support

           1       0.56      0.75      0.64        12
           2       0.38      0.25      0.30        12
           3       0.67      0.67      0.67         6

    accuracy                           0.53        30
   macro avg       0.53      0.56      0.54        30
weighted avg       0.51      0.53      0.51        30


Confusion Matrix:
[[9 3 0]
 [7 3 2]
 [0 2 4]]

Accuracy: 0.533

Top 10 Most Important Features (XGBoost):
                             feature  importance
17    weather_PREC.I-1 (in)_3day_avg    0.123189
1              weather_PREC.I-1 (in)    0.107231
21           weather_swe_change_1day    0.085954
3            weather_TMAX.D-1 (degC)    0.070296
6              weather_SNWD.I-1 (in)    0.069234
11  weather_TMAX.D-1 (degC)_3day_avg    0.062121
12  weather_TMAX.D-1 (degC)_7day_avg    0.061404
5            weather_TAVG.D-1 (degC)    0.049118
0              weather_WTEQ.I-1 (in)    0.048122
22    weather_snow_depth_change_1day    0.047577

==================================================
Training SVM
==================================================

Classification Report:
/Users/hokangillot/miniconda3/lib/python3.9/site-packages/sklearn/metrics/_classification.py:1344: UndefinedMetricWarning: Precision and F-score are ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, msg_start, len(result))
/Users/hokangillot/miniconda3/lib/python3.9/site-packages/sklearn/metrics/_classification.py:1344: UndefinedMetricWarning: Precision and F-score are ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, msg_start, len(result))
/Users/hokangillot/miniconda3/lib/python3.9/site-packages/sklearn/metrics/_classification.py:1344: UndefinedMetricWarning: Precision and F-score are ill-defined and being set to 0.0 in labels with no predicted samples. Use `zero_division` parameter to control this behavior.
  _warn_prf(average, modifier, msg_start, len(result))
              precision    recall  f1-score   support

           1       0.43      0.83      0.57        12
           2       0.43      0.25      0.32        12
           3       0.00      0.00      0.00         6

    accuracy                           0.43        30
   macro avg       0.29      0.36      0.30        30
weighted avg       0.35      0.43      0.35        30


Confusion Matrix:
[[10  2  0]
 [ 9  3  0]
 [ 4  2  0]]

Accuracy: 0.433

==================================================
MODEL COMPARISON SUMMARY
==================================================
XGBoost: 0.533
Random Forest: 0.467
SVM: 0.433
Best model: XGBoost










### 

⏺ Much better results for upper elevation! This confirms the
  elevation effect we found earlier.

  Upper Elevation Performance:

  Best Results:
  - RF + Original SNOTEL + SMOTE: 69% accuracy, 72% dangerous
  recall, 64% precision
  - RF + All Features + SMOTE: 68% accuracy, 69% dangerous recall,
  63% precision

  Performance by Elevation:

  | Elevation | Best Accuracy | Best Dangerous Recall | Best
  Precision |
  |-----------|---------------|-----------------------|------------
  ----|
  | Upper     | 69%           | 72%                   | 64%
      |
  | Lower     | 85%           | 48%                   | 48%
      |
  | Baker     | 90%           | 86%                   | 100%
      |

  Key Insights:

  1. Elevation-Performance Relationship

  - Upper elevation performs much better than lower despite more
  dangerous conditions (45% vs 15%)
  - Higher baseline danger rate makes patterns more learnable
  - Stronger weather-danger correlations at higher elevations

  2. Feature Engineering Impact

  Upper elevation shows negative impact from feature engineering:
  - Original SNOTEL: 72% dangerous recall
  - All Engineered: 69% dangerous recall
  - Overfitting with too many features on this dataset

  3. SMOTE Effectiveness

  SMOTE provides consistent improvement across all models:
  - +7-34% dangerous recall improvement
  - Most effective on Original SNOTEL features

  4. Model Choice

  - Random Forest consistently outperforms SVM
  - Original SNOTEL + SMOTE gives best dangerous detection (72%
  recall)

  Why Upper Performs Better:

  1. Higher signal-to-noise ratio - 45% dangerous vs 15% for lower
  2. Clearer weather patterns - extreme weather more directly
  causes danger
  3. Less complex terrain effects - weather station more
  representative at altitude
  4. Stronger physical relationships - temperature/precipitation
  effects amplified

  Recommendation: Focus on upper elevation modeling - it has both
  the highest risk and best predictability!