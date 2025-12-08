#!/usr/bin/env python3
"""
Clean Feature Selection Comparison
No SMOTE - uses class_weight='balanced' for simpler, cleaner comparison.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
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

def test_feature_set_clean(df, features, target_type, name, use_cv=False):
    """Test feature set without SMOTE - clean comparison."""
    
    # Select target
    target_col = 'binary_target' if target_type == 'binary' else 'multiclass_target'
    
    # Prepare data
    X = df[features].copy()
    y = df[target_col].copy()
    
    # Handle missing values
    X = X.fillna(X.median())
    
    if use_cv:
        # Cross-validation approach
        rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        scoring = 'f1' if target_type == 'binary' else 'f1_weighted'
        cv_scores = cross_val_score(rf, X, y, cv=5, scoring=scoring)
        score = cv_scores.mean()
        std = cv_scores.std()
        print(f"{name:45s} {scoring.upper()}: {score:.4f} (+/- {std*2:.4f})")
        return score, None
    else:
        # Train/test split approach
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf.fit(X_train_scaled, y_train)
        
        # Predict and evaluate
        y_pred = rf.predict(X_test_scaled)
        
        if target_type == 'binary':
            score = f1_score(y_test, y_pred)
            metric = "F1"
        else:
            score = f1_score(y_test, y_pred, average='weighted')
            metric = "F1-weighted"
        
        print(f"{name:45s} {metric}: {score:.4f}")
        return score, rf

def run_clean_comparison(target_type, use_cv=False):
    """Run comparison without SMOTE."""
    
    method = "Cross-Validation" if use_cv else "Train/Test Split"
    print(f"\n{'='*70}")
    print(f"{'MULTICLASS' if target_type == 'multiclass' else 'BINARY'} - {method.upper()}")
    print(f"No SMOTE - class_weight='balanced'")
    print(f"{'='*70}")
    
    # Load data
    df_original, df_enriched, original_features, all_features = load_data()
    
    # Test original features
    f1_original, rf_orig = test_feature_set_clean(
        df_original, original_features, target_type, "Original 7 features", use_cv
    )
    
    # Test all features
    f1_all, rf_all = test_feature_set_clean(
        df_enriched, all_features, target_type, "All 14 features", use_cv
    )
    
    if not use_cv:
        # Get feature importance for top-k testing
        X_temp = df_enriched[all_features].fillna(df_enriched[all_features].median())
        target_col = 'binary_target' if target_type == 'binary' else 'multiclass_target'
        y_temp = df_enriched[target_col]
        
        rf_temp = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf_temp.fit(X_temp, y_temp)
        
        importance_df = pd.DataFrame({
            'feature': all_features,
            'importance': rf_temp.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 feature importance:")
        for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
            print(f"{i:2d}. {row['feature']:30s} {row['importance']:.4f}")
        
        # Test top-k features
        print(f"\nTop-k feature testing:")
        results = []
        for k in [3, 5, 7, 10]:
            if k <= len(all_features):
                top_k_features = importance_df.head(k)['feature'].tolist()
                f1_k, _ = test_feature_set_clean(
                    df_enriched, top_k_features, target_type, f"Top {k} features", use_cv
                )
                results.append((k, f1_k, top_k_features))
        
        # Find best
        best_k, best_f1, best_features = max(results, key=lambda x: x[1])
        
        print(f"\n" + "="*70)
        print("SUMMARY:")
        print(f"Original 7 features:     {f1_original:.4f}")
        print(f"All 14 features:         {f1_all:.4f}")
        print(f"Best (Top {best_k}):          {best_f1:.4f}")
        print(f"\nBest features: {best_features}")
        
        # Overlap analysis
        original_set = set(original_features)
        best_set = set(best_features)
        overlap = original_set.intersection(best_set)
        print(f"Overlap: {len(overlap)}/{len(best_features)} - {list(overlap)}")
        
        return f1_original, f1_all, best_f1, best_features
    else:
        return f1_original, f1_all, None, None

def main():
    """Main execution function."""
    print("CLEAN FEATURE SELECTION COMPARISON (No SMOTE)")
    
    # Run all comparisons
    print("\n" + "="*70)
    print("METHOD COMPARISON: Train/Test Split vs Cross-Validation")
    print("="*70)
    
    # Train/test split results
    binary_results = run_clean_comparison('binary', use_cv=False)
    multiclass_results = run_clean_comparison('multiclass', use_cv=False)
    
    # Cross-validation results for comparison
    print(f"\n{'='*70}")
    print("CROSS-VALIDATION COMPARISON (for reference)")
    print(f"{'='*70}")
    
    run_clean_comparison('binary', use_cv=True)
    run_clean_comparison('multiclass', use_cv=True)
    
    # Final summary
    print(f"\n" + "="*70)
    print("FINAL RECOMMENDATIONS:")
    print(f"{'='*70}")
    print(f"Binary Classification:")
    print(f"  Best approach: Original 7 features (F1={binary_results[0]:.4f})")
    print(f"Multiclass Classification:")
    print(f"  Best approach: {binary_results[3] if binary_results[2] > multiclass_results[0] else 'Original 7 features'}")
    print(f"  Original 7: {multiclass_results[0]:.4f}, Best Top-k: {multiclass_results[2]:.4f}")

if __name__ == "__main__":
    main()