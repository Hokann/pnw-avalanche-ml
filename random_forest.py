#!/usr/bin/env python3
"""
Random Forest Model for Avalanche Prediction
Final version using the clean, reproduced dataset.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
import warnings
import ast

warnings.filterwarnings('ignore')

def load_data():
    """Load the cleaned, reproduced upper elevation dataset."""
    try:
        df = pd.read_csv('../data/enriched_datasets/northcascades_upper_training_enriched.csv')
    except FileNotFoundError:
        print("Error: Dataset not found. Make sure you have run the latest build_training_datasets.py.")
        return None, None, None

    # Use the new, cleaner feature names
    #features = ['Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)', 'snow_density', 'precip_change_24h', 'month', 'day_of_year', 'week_of_year']
    features = [
        'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
        'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)'
    ]    
    # Use the new 'danger_level' target column
    target = 'danger_level'
    df['binary_target'] = (df[target] >= 3).astype(int)
    
    return df, features, 'binary_target'

def prepare_data(df, features, target):
    """Prepare features and target. Handle missing values."""
    X = df[features].copy()
    y = df[target].copy()
    
    # Handle missing values - fill with median
    print(f"Missing values before cleaning:")
    missing_counts = X.isnull().sum()
    for col, count in missing_counts.items():
        if count > 0:
            print(f"  {col}: {count}")
    
    # Fill missing values with median (robust to outliers)
    X = X.fillna(X.median())
    
    # Remove any rows where target is missing
    mask = y.notna()
    X = X[mask]
    y = y[mask]
    
    print(f"Final dataset after cleaning: {X.shape[0]} samples, {X.shape[1]} features")
    
    return X, y

def evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    """Evaluate model performance using Random Forest with SMOTE"""
    
    # Double-check for NaN values before scaling
    if X_train.isnull().any().any():
        print("Warning: NaN values found in X_train, filling with median...")
        X_train = X_train.fillna(X_train.median())
    
    if X_test.isnull().any().any():
        print("Warning: NaN values found in X_test, filling with median...")
        X_test = X_test.fillna(X_test.median())
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Final check for NaN/inf values in scaled data
    if not np.isfinite(X_train_scaled).all():
        print("Warning: Non-finite values in X_train_scaled, replacing with zeros...")
        X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    
    if not np.isfinite(X_test_scaled).all():
        print("Warning: Non-finite values in X_test_scaled, replacing with zeros...")
        X_test_scaled = np.nan_to_num(X_test_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    
    min_class_size = pd.Series(y_train).value_counts().min()
    if min_class_size >= 2:
        k_neighbors = min(5, min_class_size - 1)
        if k_neighbors > 0:
            sampler = SMOTE(random_state=42, k_neighbors=k_neighbors)
            X_train_resampled, y_train_resampled = sampler.fit_resample(X_train_scaled, y_train)
        else:
            X_train_resampled, y_train_resampled = X_train_scaled, y_train
    else:
        X_train_resampled, y_train_resampled = X_train_scaled, y_train

    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"\n{model_name}:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    return {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'f1': f1}

def main():
    """Main execution"""
    print("Running Random Forest model with FINAL cleaned and reproduced dataset...")
    
    df, features, target = load_data()
    
    if df is None:
        return

    X, y = prepare_data(df, features, target)
    
    print(f"Data prepared: {len(X)} samples.")
    print(f"Class distribution: {y.value_counts(normalize=True).to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Baseline model
    baseline_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    evaluate_model(baseline_model, "Baseline RF (Final Clean Dataset)", X_train, X_test, y_train, y_test)
    
    # Optimized model
    params_str = "{'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200}"
    params = ast.literal_eval(params_str)
    params['random_state'] = 42
    optimized_model = RandomForestClassifier(**params)
    evaluate_model(optimized_model, "Optimized RF (Final Clean Dataset)", X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()