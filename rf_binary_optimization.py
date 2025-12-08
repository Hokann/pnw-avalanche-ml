#!/usr/bin/env python3
"""
Random Forest Binary Classification Optimization
Testing different approaches to improve performance
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTEENN, SMOTETomek
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load the training dataset"""
    df = pd.read_csv('../data/processed/westslopesnorth_upper_training.csv')
    
    # Convert to binary classification: Safe (1-2) vs Dangerous (3-4)
    df['binary_danger'] = (df['danger_level'] >= 3).astype(int)
    
    # Original SNOTEL features
    original_features = [
        'Snow_Water_Equiv (in)',
        'Precipitation_Accumulation (in)', 
        'Observed_Temp (degC)',
        'Max_Temp (degC)',
        'Min_Temp (degC)',
        'Avg_Temp (degC)',
        'Snow_Depth (in)'
    ]
    
    return df, original_features

def prepare_data(df, features, target):
    """Prepare features and target for modeling"""
    X = df[features].copy()
    y = df[target].copy()
    
    # Handle any missing values
    X = X.fillna(0)
    
    return X, y

def test_sampling_strategies(X_train, X_test, y_train, y_test, rf_params):
    """Test different sampling strategies"""
    print("\n" + "="*60)
    print("TESTING DIFFERENT SAMPLING STRATEGIES")
    print("="*60)
    
    strategies = {
        'No Sampling': None,
        'SMOTE (k=3)': SMOTE(random_state=42, k_neighbors=3),
        'SMOTE (k=5)': SMOTE(random_state=42, k_neighbors=5),
        'SMOTE (k=7)': SMOTE(random_state=42, k_neighbors=7),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42, k_neighbors=5),
        'ADASYN': ADASYN(random_state=42, n_neighbors=5),
        'RandomUnderSampler': RandomUnderSampler(random_state=42),
        'SMOTETomek': SMOTETomek(random_state=42),
        'SMOTEENN': SMOTEENN(random_state=42)
    }
    
    results = []
    
    for strategy_name, sampler in strategies.items():
        print(f"\nTesting {strategy_name}...")
        
        if sampler is None:
            X_train_resampled, y_train_resampled = X_train, y_train
        else:
            try:
                X_train_resampled, y_train_resampled = sampler.fit_resample(X_train, y_train)
            except Exception as e:
                print(f"  Failed: {e}")
                continue
        
        print(f"  Training samples: {len(y_train_resampled)}")
        print(f"  Class balance: Safe={sum(y_train_resampled==0)}, Dangerous={sum(y_train_resampled==1)}")
        
        # Train and evaluate
        rf = RandomForestClassifier(**rf_params)
        rf.fit(X_train_resampled, y_train_resampled)
        y_pred = rf.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"  Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        results.append({
            'strategy': strategy_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'training_samples': len(y_train_resampled)
        })
    
    return results

def test_rf_hyperparameters(X_train, X_test, y_train, y_test, best_sampler):
    """Test different Random Forest hyperparameters"""
    print("\n" + "="*60)
    print("TESTING DIFFERENT RF HYPERPARAMETERS")
    print("="*60)
    
    # Apply best sampling strategy
    if best_sampler is not None:
        X_train_resampled, y_train_resampled = best_sampler.fit_resample(X_train, y_train)
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    param_sets = [
        # Original optimized params
        {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200},
        # More conservative (less overfitting)
        {'max_depth': 10, 'max_features': 'sqrt', 'min_samples_leaf': 5, 'n_estimators': 200},
        # More aggressive
        {'max_depth': 20, 'max_features': None, 'min_samples_leaf': 1, 'n_estimators': 300},
        # Focused on recall
        {'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 2, 'n_estimators': 250},
        # Balanced approach
        {'max_depth': 15, 'max_features': 'sqrt', 'min_samples_leaf': 4, 'n_estimators': 200},
    ]
    
    results = []
    
    for i, params in enumerate(param_sets):
        print(f"\nTesting parameter set {i+1}: {params}")
        
        rf = RandomForestClassifier(random_state=42, **params)
        rf.fit(X_train_resampled, y_train_resampled)
        y_pred = rf.predict(X_test)
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"  Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        results.append({
            'params': params,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })
    
    return results

def test_feature_scaling(X_train, X_test, y_train, y_test, best_sampler, best_params):
    """Test if feature scaling helps"""
    print("\n" + "="*60)
    print("TESTING FEATURE SCALING")
    print("="*60)
    
    # Apply best sampling strategy
    if best_sampler is not None:
        X_train_resampled, y_train_resampled = best_sampler.fit_resample(X_train, y_train)
    else:
        X_train_resampled, y_train_resampled = X_train, y_train
    
    # Test without scaling
    print("\nWithout scaling:")
    rf = RandomForestClassifier(random_state=42, **best_params)
    rf.fit(X_train_resampled, y_train_resampled)
    y_pred = rf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"  Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    
    # Test with scaling
    print("\nWith StandardScaler:")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)
    X_test_scaled = scaler.transform(X_test)
    
    rf = RandomForestClassifier(random_state=42, **best_params)
    rf.fit(X_train_scaled, y_train_resampled)
    y_pred = rf.predict(X_test_scaled)
    
    accuracy_scaled = accuracy_score(y_test, y_pred)
    precision_scaled = precision_score(y_test, y_pred, zero_division=0)
    recall_scaled = recall_score(y_test, y_pred, zero_division=0)
    f1_scaled = f1_score(y_test, y_pred, zero_division=0)
    
    print(f"  Accuracy: {accuracy_scaled:.4f}, Precision: {precision_scaled:.4f}, Recall: {recall_scaled:.4f}, F1: {f1_scaled:.4f}")
    
    return {'without_scaling': (accuracy, precision, recall, f1),
            'with_scaling': (accuracy_scaled, precision_scaled, recall_scaled, f1_scaled)}

def main():
    """Main optimization pipeline"""
    print("RANDOM FOREST BINARY CLASSIFICATION OPTIMIZATION")
    print("="*70)
    
    # Load data
    df, features = load_data()
    X, y = prepare_data(df, features, 'binary_danger')
    
    print(f"Dataset: {len(df)} samples, {len(features)} features")
    print(f"Class distribution: Safe={sum(y==0)}, Dangerous={sum(y==1)}")
    print(f"Class imbalance ratio: {sum(y==1)/len(y):.3f}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Original parameters
    original_params = {
        'max_depth': 15,
        'max_features': None,
        'min_samples_leaf': 3,
        'n_estimators': 200,
        'random_state': 42
    }
    
    # Test sampling strategies
    sampling_results = test_sampling_strategies(X_train, X_test, y_train, y_test, original_params)
    
    # Find best sampling strategy based on F1 score
    best_sampling = max(sampling_results, key=lambda x: x['f1_score'])
    print(f"\nBest sampling strategy: {best_sampling['strategy']} (F1: {best_sampling['f1_score']:.4f})")
    
    # Get the best sampler
    samplers = {
        'No Sampling': None,
        'SMOTE (k=3)': SMOTE(random_state=42, k_neighbors=3),
        'SMOTE (k=5)': SMOTE(random_state=42, k_neighbors=5),
        'SMOTE (k=7)': SMOTE(random_state=42, k_neighbors=7),
        'BorderlineSMOTE': BorderlineSMOTE(random_state=42, k_neighbors=5),
        'ADASYN': ADASYN(random_state=42, n_neighbors=5),
        'RandomUnderSampler': RandomUnderSampler(random_state=42),
        'SMOTETomek': SMOTETomek(random_state=42),
        'SMOTEENN': SMOTEENN(random_state=42)
    }
    best_sampler = samplers[best_sampling['strategy']]
    
    # Test hyperparameters with best sampling
    hyperparams_results = test_rf_hyperparameters(X_train, X_test, y_train, y_test, best_sampler)
    
    # Find best hyperparameters
    best_hyperparams = max(hyperparams_results, key=lambda x: x['f1_score'])
    print(f"\nBest hyperparameters: {best_hyperparams['params']} (F1: {best_hyperparams['f1_score']:.4f})")
    
    # Test feature scaling
    scaling_results = test_feature_scaling(X_train, X_test, y_train, y_test, best_sampler, best_hyperparams['params'])
    
    # Final summary
    print("\n" + "="*70)
    print("OPTIMIZATION SUMMARY")
    print("="*70)
    print(f"Best sampling strategy: {best_sampling['strategy']}")
    print(f"Best hyperparameters: {best_hyperparams['params']}")
    print(f"Best F1 score: {best_hyperparams['f1_score']:.4f}")
    print(f"Best recall: {best_hyperparams['recall']:.4f}")
    print(f"Best accuracy: {best_hyperparams['accuracy']:.4f}")
    
    # Save results
    results_df = pd.DataFrame(sampling_results)
    results_df.to_csv('../results/rf_binary_optimization.csv', index=False)
    print(f"\nResults saved to: ../results/rf_binary_optimization.csv")

if __name__ == "__main__":
    main()