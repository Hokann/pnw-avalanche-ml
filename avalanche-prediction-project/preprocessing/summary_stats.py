import pandas as pd
import numpy as np
from correlation_analysis import loadDataset

df = loadDataset()
# Use describe() for a statistical summary of numeric features
# Select only numeric columns for describe() to work properly
numeric_df = df.select_dtypes(include=np.number)
print(numeric_df.describe().round(2))
# save to a CSV file
path = '../results/summary_statistics.csv'
numeric_df.describe().round(2).to_csv(path)
print(f"Saved summary statistics to: {path}")