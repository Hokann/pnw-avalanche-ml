#!/usr/bin/env python3
"""
Random Forest Feature Selection Test Script
Tests the complete feature selection workflow:
1. Train RF with all features
2. Extract feature importance
3. Retrain with top-k features
4. Cross-validate for stability
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_dataset(dataset_path):
    """Load and prepare dataset for training."""
    df = pd.read_csv(dataset_path)
    
    # Separate features and target
    target_col = 'danger_level'
    
    # Exclude non-numeric columns
    exclude_cols = [target_col, 'forecast_date', 'weather_date']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # Select only numeric features
    X = df[feature_cols].select_dtypes(include=[np.number])
    y = df[target_col]
    
    # Update feature_cols to only include numeric columns
    feature_cols = list(X.columns)
    
    # Handle missing values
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
    
    # Encode target if it's categorical
    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y)
    
    print(f"Final dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Numeric features selected: {feature_cols}")
    
    return X, y, feature_cols

def train_full_model(X, y):
    """Step 1: Train RF with all features."""
    print("Step 1: Training Random Forest with all features...")
    
    rf_full = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'  # Handle class imbalance
    )
    
    rf_full.fit(X, y)
    
    # Get baseline performance with cross-validation
    cv_scores = cross_val_score(rf_full, X, y, cv=5, scoring='f1_weighted')
    
    print(f"Full model CV F1-weighted: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return rf_full, cv_scores.mean()

def extract_feature_importance(rf_model, feature_names):
    """Step 2: Extract and visualize feature importance."""
    print("\nStep 2: Extracting feature importance...")
    
    importance = rf_model.feature_importances_
    
    # Create importance dataframe
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance Ranking:")
    for i, (_, row) in enumerate(importance_df.iterrows(), 1):
        print(f"{i:2d}. {row['feature']:30s} {row['importance']:.4f}")
    
    # Plot feature importance
    plt.figure(figsize=(10, 8))
    sns.barplot(data=importance_df.head(15), x='importance', y='feature')
    plt.title('Random Forest Feature Importance (Top 15)')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('rf_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return importance_df

def test_top_k_features(X, y, importance_df, k_values=[3, 5, 7, 10]):
    """Step 3: Test different numbers of top features."""
    print(f"\nStep 3: Testing top-k feature performance...")
    
    results = []
    
    for k in k_values:
        if k > len(importance_df):
            continue
            
        # Select top k features
        top_features = importance_df.head(k)['feature'].tolist()
        X_reduced = X[top_features]
        
        # Train model with reduced features
        rf_reduced = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        
        # Cross-validate
        cv_scores = cross_val_score(rf_reduced, X_reduced, y, cv=5, scoring='f1_weighted')
        
        results.append({
            'k': k,
            'features': top_features,
            'cv_f1': cv_scores.mean(),
            'cv_std': cv_scores.std()
        })
        
        print(f"Top {k:2d} features - CV F1: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    return results

def cross_validate_stability(X, y, importance_df, top_k=5, n_folds=10):
    """Step 4: Test feature selection stability across CV folds."""
    print(f"\nStep 4: Testing feature selection stability with {n_folds}-fold CV...")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    feature_selection_stability = []
    performance_stability = []
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx] if hasattr(y, 'iloc') else y[train_idx], y.iloc[val_idx] if hasattr(y, 'iloc') else y[val_idx]
        
        # Train model on fold
        rf_fold = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf_fold.fit(X_train_fold, y_train_fold)
        
        # Get feature importance for this fold
        fold_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_fold.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Get top k features for this fold
        fold_top_features = fold_importance.head(top_k)['feature'].tolist()
        feature_selection_stability.append(fold_top_features)
        
        # Test performance with these features
        rf_reduced = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
        rf_reduced.fit(X_train_fold[fold_top_features], y_train_fold)
        val_pred = rf_reduced.predict(X_val_fold[fold_top_features])
        val_f1 = f1_score(y_val_fold, val_pred, average='weighted')
        performance_stability.append(val_f1)
    
    # Analyze stability
    all_selected_features = set()
    for features in feature_selection_stability:
        all_selected_features.update(features)
    
    print(f"\nStability Analysis (top {top_k} features):")
    print(f"Total unique features selected: {len(all_selected_features)}")
    print(f"Performance stability: {np.mean(performance_stability):.4f} (+/- {np.std(performance_stability) * 2:.4f})")
    
    # Feature selection frequency
    feature_freq = {}
    for features in feature_selection_stability:
        for feature in features:
            feature_freq[feature] = feature_freq.get(feature, 0) + 1
    
    print(f"\nFeature selection frequency (out of {n_folds} folds):")
    for feature, freq in sorted(feature_freq.items(), key=lambda x: x[1], reverse=True):
        print(f"{feature:30s} {freq:2d}/{n_folds} ({freq/n_folds*100:5.1f}%)")
    
    return feature_selection_stability, performance_stability, feature_freq

def main():
    """Main execution function."""
    print("RANDOM FOREST FEATURE SELECTION TEST")
    print("=" * 50)
    
    # Load dataset - adjust path as needed
    dataset_path = Path(__file__).parent.parent / 'data' / 'enriched_datasets' / 'northcascades_upper_training_enriched.csv'
    
    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        print("Please check the path or run feature engineering first.")
        return
    
    # Load data
    X, y, feature_names = load_dataset(dataset_path)
    print(f"\nDataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_names}")
    
    # Step 1: Train full model
    rf_full, baseline_score = train_full_model(X, y)
    
    # Step 2: Extract feature importance
    importance_df = extract_feature_importance(rf_full, feature_names)
    
    # Step 3: Test top-k features
    k_results = test_top_k_features(X, y, importance_df)
    
    # Step 4: Cross-validate stability
    stability_results = cross_validate_stability(X, y, importance_df, top_k=5)
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Baseline (all features): {baseline_score:.4f}")
    
    print("\nTop-k results:")
    for result in k_results:
        print(f"Top {result['k']:2d}: {result['cv_f1']:.4f} (+/- {result['cv_std']*2:.4f})")
    
    # Find best k
    best_result = max(k_results, key=lambda x: x['cv_f1'])
    print(f"\nBest performance: Top {best_result['k']} features with F1={best_result['cv_f1']:.4f}")
    print(f"Best features: {best_result['features']}")

if __name__ == "__main__":
    main()