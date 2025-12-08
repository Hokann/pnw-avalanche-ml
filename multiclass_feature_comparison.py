#!/usr/bin/env python3
"""
Multiclass Feature Selection Comparison
Applies SMOTE AFTER feature selection to avoid data leakage.
Tests both binary and multiclass targets.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

def load_data():
    """Load datasets for comparison."""
    # Original dataset
    df_original = pd.read_csv('../data/datasets/northcascades_upper_training.csv')
    original_features = [
        'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
        'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)'
    ]
    
    # Enriched dataset
    df_enriched = pd.read_csv('../data/enriched_datasets/northcascades_upper_training_enriched.csv')
    exclude_cols = ['danger_level', 'forecast_date', 'weather_date']
    all_features = [col for col in df_enriched.columns if col not in exclude_cols]
    all_features = df_enriched[all_features].select_dtypes(include=[np.number]).columns.tolist()
    
    # Create targets
    for df in [df_original, df_enriched]:
        df['binary_target'] = (df['danger_level'] >= 3).astype(int)
        df['multiclass_target'] = df['danger_level']
    
    return df_original, df_enriched, original_features, all_features

def get_feature_importance_properly(X_train, y_train, feature_names):
    """Get feature importance on training data only (before SMOTE)."""
    # Train RF on original training data to get importance
    rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_temp.fit(X_train, y_train)
    
    # Get importance ranking
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_temp.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return importance_df

def test_feature_set_proper(df, features, target_type, name):
    """Test feature set with proper SMOTE timing."""
    
    # Select target
    if target_type == 'binary':
        target_col = 'binary_target'
    else:
        target_col = 'multiclass_target'
    
    # Prepare data
    X = df[features].copy()
    y = df[target_col].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Apply SMOTE AFTER feature selection
    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    
    # Train final model
    if target_type == 'binary':
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    
    rf.fit(X_train_smote, y_train_smote)
    
    # Predict and evaluate
    y_pred = rf.predict(X_test_scaled)
    
    if target_type == 'binary':
        f1 = f1_score(y_test, y_pred)
        scoring_method = "F1"
    else:
        f1 = f1_score(y_test, y_pred, average='weighted')
        scoring_method = "F1-weighted"
    
    print(f"{name:45s} {scoring_method}: {f1:.4f}")
    
    return f1, rf, X_train_scaled, y_train

def run_comparison(target_type):
    """Run complete comparison for binary or multiclass."""
    
    print(f"\n{'='*70}")
    print(f"{'MULTICLASS' if target_type == 'multiclass' else 'BINARY'} CLASSIFICATION COMPARISON")
    print(f"Proper SMOTE timing (after feature selection)")
    print(f"{'='*70}")
    
    # Load data
    df_original, df_enriched, original_features, all_features = load_data()
    
    print(f"Original features: {len(original_features)}")
    print(f"All features: {len(all_features)}")
    print(f"Target: {target_type}")
    print()
    
    # Test 1: Original 7 features
    f1_original, rf_orig, _, _ = test_feature_set_proper(
        df_original, original_features, target_type, "Original 7 features"
    )
    
    # Test 2: All features
    f1_all, rf_all, X_train_all, y_train_all = test_feature_set_proper(
        df_enriched, all_features, target_type, "All features (14)"
    )
    
    # Get feature importance from training data only (proper way)
    importance_df = get_feature_importance_properly(X_train_all, y_train_all, all_features)
    
    print(f"\nFeature importance (from training data only):")
    for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
        print(f"{i:2d}. {row['feature']:30s} {row['importance']:.4f}")
    
    # Test different k values with proper feature selection
    print(f"\nTesting top-k features (with proper SMOTE timing):")
    results = []
    
    for k in [3, 5, 7, 10]:
        if k <= len(all_features):
            top_k_features = importance_df.head(k)['feature'].tolist()
            f1_k, _, _, _ = test_feature_set_proper(
                df_enriched, top_k_features, target_type, f"Top {k} features"
            )
            results.append((k, f1_k, top_k_features))
    
    # Find best k
    best_k, best_f1, best_features = max(results, key=lambda x: x[1])
    
    print(f"\n" + "="*70)
    print("SUMMARY:")
    print(f"Original 7 features:     {f1_original:.4f}")
    print(f"All 14 features:         {f1_all:.4f}")
    print(f"Best top-k (k={best_k}):      {best_f1:.4f}")
    print(f"\nBest features: {best_features}")
    
    # Check overlap with original
    original_set = set(original_features)
    best_set = set(best_features)
    overlap = original_set.intersection(best_set)
    print(f"\nOverlap with original 7: {len(overlap)}/{len(best_features)}")
    print(f"Common features: {list(overlap)}")
    
    return f1_original, f1_all, best_f1, best_features

def show_class_distribution(df, target_type):
    """Show class distribution for context."""
    if target_type == 'binary':
        target_col = 'binary_target'
    else:
        target_col = 'multiclass_target'
    
    print(f"\nClass distribution ({target_type}):")
    class_counts = df[target_col].value_counts().sort_index()
    total = len(df)
    
    for class_val, count in class_counts.items():
        print(f"  Class {class_val}: {count:3d} samples ({count/total*100:5.1f}%)")

def main():
    """Main execution function."""
    print("FEATURE SELECTION COMPARISON WITH PROPER SMOTE TIMING")
    
    # Load data for class distribution
    df_original, _, _, _ = load_data()
    
    # Show class distributions
    show_class_distribution(df_original, 'binary')
    show_class_distribution(df_original, 'multiclass')
    
    # Run binary classification comparison
    binary_results = run_comparison('binary')
    
    # Run multiclass classification comparison  
    multiclass_results = run_comparison('multiclass')
    
    # Final summary
    print(f"\n" + "="*70)
    print("FINAL COMPARISON:")
    print(f"{'Target Type':<15} {'Original 7':<12} {'All 14':<12} {'Best Top-k':<12}")
    print("-" * 70)
    print(f"{'Binary':<15} {binary_results[0]:<12.4f} {binary_results[1]:<12.4f} {binary_results[2]:<12.4f}")
    print(f"{'Multiclass':<15} {multiclass_results[0]:<12.4f} {multiclass_results[1]:<12.4f} {multiclass_results[2]:<12.4f}")

if __name__ == "__main__":
    main()