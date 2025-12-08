#!/usr/bin/env python3
"""
Random Forest Test with Old Dataset (all features)
Testing to reproduce 70% accuracy and 78% recall
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
import warnings
warnings.filterwarnings('ignore')

def load_old_dataset():
    """Load the old dataset with all engineered features"""
    df = pd.read_csv('../data/datasets/westslopesnorth_upper_training2.csv')
    
    print(f"Old dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Check which danger level column to use - should be upper for upper dataset
    danger_cols = [col for col in df.columns if 'danger_level' in col]
    print(f"Danger level columns found: {danger_cols}")
    
    # It seems like there's an error in the old dataset - it has danger_level_lower for upper
    # Let's use it anyway to reproduce the old results
    target_col = danger_cols[0]  # Use the available danger level column
    print(f"Using target column: {target_col}")
    
    # Convert to binary classification: Safe (1-2) vs Dangerous (3-4)
    df['binary_danger'] = (df[target_col] >= 3).astype(int)
    
    # Get only original SNOTEL features (the 7 basic ones)
    original_weather_features = [
        'weather_WTEQ.I-1 (in)',
        'weather_PREC.I-1 (in)', 
        'weather_TOBS.I-1 (degC)',
        'weather_TMAX.D-1 (degC)',
        'weather_TMIN.D-1 (degC)',
        'weather_TAVG.D-1 (degC)',
        'weather_SNWD.I-1 (in)'
    ]
    
    # Verify all features exist in the dataset
    available_features = [f for f in original_weather_features if f in df.columns]
    print(f"Found {len(available_features)} original weather features out of {len(original_weather_features)}")
    print(f"Features: {available_features}")
    
    weather_features = available_features
    
    return df, weather_features

def prepare_data(df, features, target):
    """Prepare features and target for modeling"""
    X = df[features].copy()
    y = df[target].copy()
    
    # Remove entries with -99.9 (missing data indicator)
    mask = ~(X == -99.9).any(axis=1)
    X = X[mask]
    y = y[mask]
    print(f"Removed {(~mask).sum()} samples with -99.9 values")
    print(f"Remaining samples: {len(X)}")
    
    # Handle any other missing values
    X = X.fillna(0)
    
    return X, y

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate model performance"""
    # Fit model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
    
    print(f"\n{model_name} Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"CV Accuracy: {cv_accuracy.mean():.4f} ± {cv_accuracy.std():.4f}")
    print(f"CV F1: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    
    # Classification report
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Dangerous']))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'cv_accuracy_mean': cv_accuracy.mean(),
        'cv_accuracy_std': cv_accuracy.std(),
        'cv_f1_mean': cv_f1.mean(),
        'cv_f1_std': cv_f1.std()
    }

def test_configurations(X, y, features):
    """Test different configurations to find best performance"""
    print("="*70)
    print("TESTING DIFFERENT CONFIGURATIONS")
    print("="*70)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Class distribution in training: Safe={sum(y_train==0)}, Dangerous={sum(y_train==1)}")
    print(f"Class distribution in test: Safe={sum(y_test==0)}, Dangerous={sum(y_test==1)}")
    
    # Test different configurations
    configs = [
        {
            'name': 'Original RF + SMOTE',
            'params': {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200, 'random_state': 42},
            'sampler': SMOTE(random_state=42, k_neighbors=5)
        },
        {
            'name': 'Original RF + BorderlineSMOTE',
            'params': {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200, 'random_state': 42},
            'sampler': BorderlineSMOTE(random_state=42, k_neighbors=5)
        },
        {
            'name': 'High Recall RF + SMOTE',
            'params': {'max_depth': 20, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'n_estimators': 300, 'random_state': 42},
            'sampler': SMOTE(random_state=42, k_neighbors=5)
        },
        {
            'name': 'Conservative RF + SMOTE',
            'params': {'max_depth': 10, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200, 'random_state': 42},
            'sampler': SMOTE(random_state=42, k_neighbors=5)
        }
    ]
    
    results = []
    
    for config in configs:
        print(f"\n{'='*50}")
        print(f"Testing: {config['name']}")
        print(f"Parameters: {config['params']}")
        print(f"{'='*50}")
        
        # Apply sampling
        if config['sampler'] is not None:
            X_train_sampled, y_train_sampled = config['sampler'].fit_resample(X_train, y_train)
            print(f"After sampling: {len(X_train_sampled)} samples")
            print(f"Class balance: Safe={sum(y_train_sampled==0)}, Dangerous={sum(y_train_sampled==1)}")
        else:
            X_train_sampled, y_train_sampled = X_train, y_train
        
        # Create and evaluate model
        rf = RandomForestClassifier(**config['params'])
        result = evaluate_model(rf, X_train_sampled, X_test, y_train_sampled, y_test, config['name'])
        result['config_name'] = config['name']
        results.append(result)
    
    return results

def test_feature_importance(X, y, features):
    """Analyze feature importance"""
    print("="*70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*70)
    
    # Split and sample data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    
    # Train model
    rf = RandomForestClassifier(
        max_depth=15, max_features=None, min_samples_leaf=3, 
        n_estimators=200, random_state=42
    )
    rf.fit(X_train_smote, y_train_smote)
    
    # Get feature importance
    importance = rf.feature_importances_
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("\nTop 15 Most Important Features:")
    print(feature_importance.head(15).to_string(index=False))
    
    return feature_importance

def main():
    """Main execution"""
    print("RANDOM FOREST TEST WITH OLD DATASET (ALL FEATURES)")
    print("="*70)
    
    # Load old dataset
    df, features = load_old_dataset()
    
    print(f"\nDataset info:")
    print(f"Shape: {df.shape}")
    print(f"Features: {len(features)}")
    
    # Prepare data
    X, y = prepare_data(df, features, 'binary_danger')
    
    print(f"\nAfter preprocessing:")
    print(f"Samples: {len(X)}")
    print(f"Features: {len(features)}")
    print(f"Class distribution: Safe={sum(y==0)}, Dangerous={sum(y==1)}")
    print(f"Class imbalance ratio: {sum(y==1)/len(y):.3f}")
    
    # Test configurations
    results = test_configurations(X, y, features)
    
    # Find best configuration
    best_result = max(results, key=lambda x: x['recall'])  # Focus on recall
    print(f"\n{'='*70}")
    print("BEST CONFIGURATION FOR RECALL")
    print(f"{'='*70}")
    print(f"Configuration: {best_result['config_name']}")
    print(f"Recall: {best_result['recall']:.4f}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")
    print(f"F1-Score: {best_result['f1_score']:.4f}")
    
    # Feature importance analysis
    feature_importance = test_feature_importance(X, y, features)
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('../results/rf_old_dataset_results.csv', index=False)
    feature_importance.to_csv('../results/rf_feature_importance_old_dataset.csv', index=False)
    
    print(f"\nResults saved to: ../results/rf_old_dataset_results.csv")
    print(f"Feature importance saved to: ../results/rf_feature_importance_old_dataset.csv")

if __name__ == "__main__":
    main()