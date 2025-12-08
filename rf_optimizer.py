#!/usr/bin/env python3
"""
Random Forest Hyperparameter Optimization
Uses GridSearchCV with StratifiedKFold and proper SMOTE application.
Tests original 7 features for binary classification.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score, make_scorer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
import time

warnings.filterwarnings('ignore')

def load_data():
    """Load dataset with original 7 features."""
    df = pd.read_csv('../data/enriched_datasets/northcascades_upper_training_enriched.csv')
    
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
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")
    print(f"Features: {features}")
    
    return X, y

def create_pipeline():
    """Create pipeline with scaling, SMOTE, and RandomForest."""
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('rf', RandomForestClassifier(random_state=42, n_jobs=1))
    ])
    return pipeline

def optimize_rf():
    """Perform hyperparameter optimization using GridSearchCV."""
    
    print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
    print("=" * 60)
    
    # Load data
    X, y = load_data()
    
    # Split data first (proper way)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Create pipeline
    pipeline = create_pipeline()
    
    # Define hyperparameter grid
    param_grid = {
        'rf__n_estimators': [100, 200],
        'rf__max_depth': [10, 15, 20, None],
        'rf__min_samples_leaf': [1, 2, 3, 5],
        'rf__max_features': ['sqrt', None]
    }
    
    print(f"\nHyperparameter grid:")
    for param, values in param_grid.items():
        print(f"  {param}: {values}")
    
    total_combinations = 1
    for values in param_grid.values():
        total_combinations *= len(values)
    print(f"\nTotal combinations: {total_combinations}")
    
    # Create GridSearchCV with proper cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='f1',  # Optimize for F1 score
        n_jobs=-1,
        verbose=1,
        return_train_score=True
    )
    
    # Fit grid search
    print(f"\nStarting grid search with {cv.get_n_splits()} fold cross-validation...")
    start_time = time.time()
    
    grid_search.fit(X_train, y_train)
    
    elapsed_time = time.time() - start_time
    print(f"Grid search completed in {elapsed_time:.1f} seconds")
    
    # Get best parameters and scores
    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_
    
    print(f"\n" + "=" * 60)
    print("GRID SEARCH RESULTS")
    print("=" * 60)
    print(f"Best CV F1 Score: {best_cv_score:.4f}")
    print(f"Best Parameters: {best_params}")
    
    # Test on hold-out test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    test_f1 = f1_score(y_test, y_pred)
    
    print(f"\nTest Set Performance:")
    print(f"Test F1 Score: {test_f1:.4f}")
    
    # Detailed classification report
    print(f"\nDetailed Classification Report (Test Set):")
    print(classification_report(y_test, y_pred, target_names=['Low Risk (0-2)', 'High Risk (3-4)']))
    
    # Cross-validation statistics
    cv_results = grid_search.cv_results_
    best_index = grid_search.best_index_
    
    cv_scores = cv_results['split0_test_score'][best_index:best_index+1][0], \
                cv_results['split1_test_score'][best_index:best_index+1][0], \
                cv_results['split2_test_score'][best_index:best_index+1][0], \
                cv_results['split3_test_score'][best_index:best_index+1][0], \
                cv_results['split4_test_score'][best_index:best_index+1][0]
    
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    
    print(f"\nCross-Validation Statistics:")
    print(f"CV Scores: {[f'{score:.4f}' for score in cv_scores]}")
    print(f"CV Mean: {cv_mean:.4f}")
    print(f"CV Std: {cv_std:.4f}")
    
    # Compare with expected results
    expected_params = {
        'rf__max_depth': 15,
        'rf__max_features': None,
        'rf__min_samples_leaf': 3,
        'rf__n_estimators': 200
    }
    expected_f1 = 0.7042
    
    print(f"\n" + "=" * 60)
    print("COMPARISON WITH EXPECTED RESULTS")
    print("=" * 60)
    print(f"Expected F1: {expected_f1:.4f}")
    print(f"Actual CV F1: {best_cv_score:.4f}")
    print(f"Difference: {abs(best_cv_score - expected_f1):.4f}")
    
    print(f"\nExpected Params: {expected_params}")
    print(f"Actual Params: {best_params}")
    
    params_match = all(best_params.get(k) == v for k, v in expected_params.items())
    print(f"Parameters Match: {params_match}")
    
    # Save results
    results = {
        'best_cv_f1': best_cv_score,
        'test_f1': test_f1,
        'best_params': best_params,
        'cv_scores': cv_scores,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'params_match_expected': params_match,
        'expected_f1': expected_f1,
        'f1_difference': abs(best_cv_score - expected_f1)
    }
    
    return results, best_model

def detailed_analysis():
    """Run additional analysis to try to match expected results."""
    
    print(f"\n" + "=" * 60)
    print("DETAILED ANALYSIS - TESTING DIFFERENT CONFIGURATIONS")
    print("=" * 60)
    
    X, y = load_data()
    
    # Try different configurations to match expected results
    configurations = [
        {
            'name': 'Expected Config',
            'params': {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200},
            'target': 0.7042
        },
        {
            'name': 'No SMOTE + class_weight',
            'params': {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200, 'class_weight': 'balanced'},
            'target': 0.7042,
            'no_smote': True
        },
        {
            'name': 'Different Random State',
            'params': {'max_depth': 15, 'max_features': None, 'min_samples_leaf': 3, 'n_estimators': 200},
            'target': 0.7042,
            'random_state': 123
        }
    ]
    
    for config in configurations:
        print(f"\n--- Testing {config['name']} ---")
        
        if config.get('no_smote', False):
            # Pipeline without SMOTE
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('rf', RandomForestClassifier(
                    random_state=42, 
                    n_jobs=1,
                    **config['params']
                ))
            ])
        else:
            # Pipeline with SMOTE
            rs = config.get('random_state', 42)
            pipeline = ImbPipeline([
                ('scaler', StandardScaler()),
                ('smote', SMOTE(random_state=rs)),
                ('rf', RandomForestClassifier(
                    random_state=rs, 
                    n_jobs=1,
                    **{k: v for k, v in config['params'].items() if k != 'class_weight'}
                ))
            ])
        
        # Cross-validate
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
        
        cv_mean = np.mean(cv_scores)
        cv_std = np.std(cv_scores)
        diff = abs(cv_mean - config['target'])
        
        print(f"CV F1 Mean: {cv_mean:.4f}")
        print(f"CV F1 Std: {cv_std:.4f}")
        print(f"Target: {config['target']:.4f}")
        print(f"Difference: {diff:.4f}")
        
        if diff < 0.01:
            print("✅ CLOSE MATCH!")
        elif diff < 0.03:
            print("⚠️  Reasonable match")
        else:
            print("❌ Significant difference")
    
    # Try original dataset without enriched features
    print(f"\n--- Testing Original Dataset ---")
    try:
        df_orig = pd.read_csv('../data/datasets/northcascades_upper_training.csv')
        features_orig = [
            'Snow_Water_Equiv (in)', 'Precipitation_Accumulation (in)', 'Observed_Temp (degC)',
            'Max_Temp (degC)', 'Min_Temp (degC)', 'Avg_Temp (degC)', 'Snow_Depth (in)'
        ]
        
        if all(f in df_orig.columns for f in features_orig):
            df_orig['binary_target'] = (df_orig['danger_level'] >= 3).astype(int)
            df_orig[features_orig] = df_orig[features_orig].fillna(df_orig[features_orig].median())
            
            X_orig = df_orig[features_orig]
            y_orig = df_orig['binary_target']
            
            print(f"Original dataset: {X_orig.shape[0]} samples")
            print(f"Class distribution: {y_orig.value_counts().to_dict()}")
            
            # Test with original data
            pipeline = ImbPipeline([
                ('scaler', StandardScaler()),
                ('smote', SMOTE(random_state=42)),
                ('rf', RandomForestClassifier(
                    random_state=42, 
                    max_depth=15,
                    max_features=None,
                    min_samples_leaf=3,
                    n_estimators=200,
                    n_jobs=1
                ))
            ])
            
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            cv_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(cv.split(X_orig, y_orig)):
                X_train_fold, X_val_fold = X_orig.iloc[train_idx], X_orig.iloc[val_idx]
                y_train_fold, y_val_fold = y_orig.iloc[train_idx], y_orig.iloc[val_idx]
                
                pipeline.fit(X_train_fold, y_train_fold)
                y_pred_fold = pipeline.predict(X_val_fold)
                f1_fold = f1_score(y_val_fold, y_pred_fold)
                cv_scores.append(f1_fold)
            
            cv_mean = np.mean(cv_scores)
            diff = abs(cv_mean - 0.7042)
            
            print(f"Original data CV F1: {cv_mean:.4f}")
            print(f"Target: 0.7042")
            print(f"Difference: {diff:.4f}")
            
            if diff < 0.01:
                print("✅ CLOSE MATCH with original dataset!")
        else:
            print("❌ Original dataset missing required features")
            
    except Exception as e:
        print(f"❌ Could not test original dataset: {e}")

def main():
    """Main execution function."""
    
    # Run optimization
    results, best_model = optimize_rf()
    
    # Run detailed analysis
    detailed_analysis()
    
    # Final summary
    print(f"\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"Grid Search Best F1: {results['best_cv_f1']:.4f}")
    print(f"Target F1: {results['expected_f1']:.4f}")
    print(f"Parameters Match Expected: {results['params_match_expected']}")
    
    if abs(results['best_cv_f1'] - results['expected_f1']) < 0.01:
        print("✅ SUCCESS: Results match expected values!")
    else:
        print("❌ MISMATCH: Results differ from expected values")
    
    print(f"\nBest Parameters: {results['best_params']}")

if __name__ == "__main__":
    main()