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