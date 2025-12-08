#!/usr/bin/env python3
"""
Test the specific expected RF configuration.
Quick test to match the expected results: F1=0.7042
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings

warnings.filterwarnings('ignore')

def test_configuration(dataset_path, use_smote=True, config_name="Test"):
    """Test a specific RF configuration."""
    
    print(f"\n=== {config_name} ===")
    
    # Load data
    df = pd.read_csv(dataset_path)
    
    # Original 7 features
    features = [
        'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
        'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)'
    ]
    
    # Binary target
    df['binary_target'] = (df['danger_level'] >= 3).astype(int)
    
    # Handle missing values
    df[features] = df[features].fillna(df[features].median())
    
    X = df[features]
    y = df['binary_target']
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    
    # Expected best parameters
    rf_params = {
        'max_depth': 15,
        'max_features': None,
        'min_samples_leaf': 3,
        'n_estimators': 200,
        'random_state': 42,
        'n_jobs': 1
    }
    
    if use_smote:
        print("Using SMOTE pipeline")
        pipeline = ImbPipeline([
            ('scaler', StandardScaler()),
            ('smote', SMOTE(random_state=42)),
            ('rf', RandomForestClassifier(**rf_params))
        ])
    else:
        print("Using class_weight='balanced'")
        rf_params['class_weight'] = 'balanced'
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('rf', RandomForestClassifier(**rf_params))
        ])
    
    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
        
        # Fit and predict
        pipeline.fit(X_train_fold, y_train_fold)
        y_pred_fold = pipeline.predict(X_val_fold)
        f1_fold = f1_score(y_val_fold, y_pred_fold)
        cv_scores.append(f1_fold)
        
        print(f"  Fold {fold + 1}: F1 = {f1_fold:.4f}")
    
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    target = 0.7042
    diff = abs(cv_mean - target)
    
    print(f"CV F1 Mean: {cv_mean:.4f}")
    print(f"CV F1 Std:  {cv_std:.4f}")
    print(f"Target F1:  {target:.4f}")
    print(f"Difference: {diff:.4f}")
    
    if diff < 0.005:
        print("✅ EXCELLENT MATCH!")
    elif diff < 0.01:
        print("✅ CLOSE MATCH!")
    elif diff < 0.03:
        print("⚠️  Reasonable match")
    else:
        print("❌ Significant difference")
    
    return cv_mean, cv_std

def main():
    """Test different configurations."""
    
    print("TESTING EXPECTED RF CONFIGURATION")
    print("Target: F1=0.7042 with params={'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200}")
    print("=" * 80)
    
    # Test configurations
    configs = [
        {
            'path': '../data/enriched_datasets/northcascades_upper_training_enriched.csv',
            'smote': True,
            'name': 'Enriched Dataset + SMOTE'
        },
        {
            'path': '../data/enriched_datasets/northcascades_upper_training_enriched.csv',
            'smote': False,
            'name': 'Enriched Dataset + class_weight'
        },
        {
            'path': '../data/datasets/northcascades_upper_training.csv',
            'smote': True,
            'name': 'Original Dataset + SMOTE'
        },
        {
            'path': '../data/datasets/northcascades_upper_training.csv',
            'smote': False,
            'name': 'Original Dataset + class_weight'
        }
    ]
    
    results = []
    
    for config in configs:
        try:
            cv_mean, cv_std = test_configuration(
                config['path'], 
                config['smote'], 
                config['name']
            )
            results.append({
                'name': config['name'],
                'f1': cv_mean,
                'std': cv_std,
                'diff': abs(cv_mean - 0.7042)
            })
        except Exception as e:
            print(f"❌ Error with {config['name']}: {e}")
    
    # Summary
    print(f"\n" + "=" * 80)
    print("SUMMARY - CLOSEST MATCHES TO TARGET F1=0.7042")
    print("=" * 80)
    
    # Sort by difference from target
    results.sort(key=lambda x: x['diff'])
    
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['name']:35s} F1={result['f1']:.4f} (diff={result['diff']:.4f})")
    
    if results and results[0]['diff'] < 0.01:
        print(f"\n✅ Best match: {results[0]['name']}")
        print(f"   F1: {results[0]['f1']:.4f} (target: 0.7042)")
    else:
        print(f"\n⚠️  No close matches found. Best difference: {results[0]['diff']:.4f}")

if __name__ == "__main__":
    main()