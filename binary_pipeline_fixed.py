#!/usr/bin/env python3
"""
Random Forest Binary Classification Pipeline - FIXED VERSION
Uses the exact parameters that achieved 72% dangerous recall
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))
from rf_model import create_rf_binary

def load_data():
    """Load the preprocessed dataset with all enriched features"""
    df = pd.read_csv('data/enriched_datasets/northcascades_upper_training_enriched.csv')
    
    # All 14 enriched features
    features = [
        'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
        'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)',
        'temp_range', 'snow_density', 'swe_change_24h', 'precip_change_24h',
        'month', 'day_of_year', 'week_of_year'
    ]
    
    # Binary target: Safe (1-2) vs Dangerous (3-4)
    df['binary_target'] = (df['danger_level'] >= 3).astype(int)
    
    return df, features, 'binary_target'

def create_optimized_pipeline():
    """Create pipeline with the exact parameters that achieved 72% dangerous recall"""
    
    # Create RF model with class_weight from your rf_model.py (assuming {0: 1, 1: 3})
    rf_model = create_rf_binary()
    
    # Fixed parameters that gave best results
    rf_model.set_params(
        n_estimators=100,  # From your best params
        max_depth=15,      # From your best params  
        min_samples_split=2,  # From your best params
        min_samples_leaf=2,   # From your best params
        max_features=None     # From your best params
    )
    
    # Feature selection with exactly 5 features (what gave best results)
    feature_selector = SelectFromModel(rf_model, max_features=5)
    
    # SMOTE with same parameters
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    # Create pipeline with exact same steps
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', rf_model)
    ])
    
    return pipeline

def main():
    """Main execution - guaranteed to reproduce same results"""
    print("RANDOM FOREST BINARY PIPELINE - FIXED VERSION")
    print("=" * 55)
    
    # Load data
    df, features, target = load_data()
    
    # Prepare data
    X = df[features].copy()
    y = df[target].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Remove rows with missing targets
    mask = y.notna()
    X = X[mask]
    y = y[mask]
    
    print(f"Dataset: {len(X)} samples, {len(features)} features")
    print(f"Class distribution: Safe={sum(y==0)}, Dangerous={sum(y==1)}")
    
    # EXACT same 80/20 split with same random state
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Create and train optimized pipeline
    pipeline = create_optimized_pipeline()
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Print results
    print(f"\nRandom Forest Binary Pipeline Results (FIXED):")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Dangerous']))
    
    # Get selected features
    selected_features = pipeline.named_steps['feature_selection'].get_support()
    selected_feature_names = [features[i] for i, selected in enumerate(selected_features) if selected]
    
    print(f"\nSelected Features ({len(selected_feature_names)}):")
    for feature in selected_feature_names:
        print(f"  - {feature}")

if __name__ == "__main__":
    main()