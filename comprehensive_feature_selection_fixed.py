#!/usr/bin/env python3
"""
Fixed Comprehensive Feature Selection for All Models - RECALL OPTIMIZED
Finds optimal feature subset for RF, SVM, and XGBoost for both binary and multiclass.
OPTIMIZED FOR RECALL (safety priority in avalanche prediction).
Fixes: SVM linear kernel, XGBoost label encoding, added top 8 and 9 features.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import warnings
import time
import xgboost as xgb

warnings.filterwarnings('ignore')

def load_data():
    """Load enriched dataset with all features."""
    df = pd.read_csv('../data/enriched_datasets/northcascades_upper_training_enriched.csv')
    
    # Get all numeric features
    exclude_cols = ['danger_level', 'forecast_date', 'weather_date']
    all_features = [col for col in df.columns if col not in exclude_cols]
    all_features = df[all_features].select_dtypes(include=[np.number]).columns.tolist()
    
    # Create targets
    df['binary_target'] = (df['danger_level'] >= 3).astype(int)
    
    # Fix multiclass target for XGBoost (needs 0-based labels)
    df['multiclass_target'] = df['danger_level']
    le = LabelEncoder()
    df['multiclass_target_encoded'] = le.fit_transform(df['danger_level'])
    
    # Handle missing values
    df[all_features] = df[all_features].fillna(df[all_features].median())
    
    return df, all_features

def create_model_pipeline(model_type, target_type):
    """Create model pipeline with preprocessing."""
    if model_type == 'rf':
        model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
        return Pipeline([('scaler', StandardScaler()), ('model', model)])
    
    elif model_type == 'svm':
        # Use linear kernel to get feature importance from coefficients
        model = SVC(kernel='linear', random_state=42, class_weight='balanced')
        return Pipeline([('scaler', StandardScaler()), ('model', model)])
    
    elif model_type == 'xgb':
        if target_type == 'multiclass':
            model = xgb.XGBClassifier(
                random_state=42, 
                eval_metric='mlogloss', 
                verbosity=0,
                objective='multi:softprob'
            )
        else:
            model = xgb.XGBClassifier(
                random_state=42, 
                eval_metric='logloss', 
                verbosity=0
            )
        return Pipeline([('scaler', StandardScaler()), ('model', model)])

def sequential_feature_selection(X, y, model_type, target_type, direction='forward', max_features=None):
    """Use Sequential Feature Selection to find optimal features."""
    
    print(f"\n{'-'*60}")
    print(f"Sequential Feature Selection: {model_type.upper()} - {target_type.upper()}")
    print(f"Direction: {direction}, Max features: {max_features if max_features else 'all'}")
    print(f"{'-'*60}")
    
    # Create model pipeline
    pipeline = create_model_pipeline(model_type, target_type)
    
    # Set scoring - OPTIMIZED FOR RECALL (safety priority in avalanche prediction)
    scoring = 'recall' if target_type == 'binary' else 'recall_weighted'
    
    # Sequential Feature Selection
    if max_features is None:
        max_features = len(X.columns)
    
    sfs = SequentialFeatureSelector(
        estimator=pipeline,
        n_features_to_select=max_features,
        direction=direction,
        scoring=scoring,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1
    )
    
    start_time = time.time()
    sfs.fit(X, y)
    elapsed_time = time.time() - start_time
    
    # Get selected features
    selected_features = X.columns[sfs.get_support()].tolist()
    
    # Evaluate the selected features
    cv_scores = cross_val_score(
        pipeline, X[selected_features], y, 
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring=scoring, n_jobs=-1
    )
    
    print(f"Selected {len(selected_features)} features in {elapsed_time:.1f}s")
    print(f"CV Recall: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print(f"Features: {selected_features}")
    
    return {
        'features': selected_features,
        'n_features': len(selected_features),
        'cv_score': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'model_type': model_type,
        'target_type': target_type,
        'direction': direction
    }

def quick_feature_importance_selection(X, y, model_type, target_type):
    """Quick feature selection based on feature importance."""
    
    print(f"\n{'-'*60}")
    print(f"Importance-Based Selection: {model_type.upper()} - {target_type.upper()}")
    print(f"{'-'*60}")
    
    pipeline = create_model_pipeline(model_type, target_type)
    scoring = 'recall' if target_type == 'binary' else 'recall_weighted'
    
    # Fit model to get importance
    pipeline.fit(X, y)
    
    # Get feature importance
    if model_type == 'rf':
        importance = pipeline['model'].feature_importances_
    elif model_type == 'xgb':
        importance = pipeline['model'].feature_importances_
    elif model_type == 'svm':
        # For SVM with linear kernel, use coefficient magnitude
        if hasattr(pipeline['model'], 'coef_'):
            if target_type == 'binary':
                importance = np.abs(pipeline['model'].coef_[0])
            else:
                # For multiclass, average across all classes
                importance = np.abs(pipeline['model'].coef_).mean(axis=0)
        else:
            print("SVM doesn't have coefficients available")
            return None, []
    
    # Rank features by importance
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print("Feature importance ranking:")
    for i, (_, row) in enumerate(importance_df.head(10).iterrows(), 1):
        print(f"{i:2d}. {row['feature']:30s} {row['importance']:.4f}")
    
    # Test different numbers of top features - ADDED 8 and 9
    results = []
    for k in [1, 2, 3, 5, 7, 8, 9, 10, len(X.columns)]:
        if k <= len(X.columns):
            top_features = importance_df.head(k)['feature'].tolist()
            
            try:
                cv_scores = cross_val_score(
                    pipeline, X[top_features], y,
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                    scoring=scoring, n_jobs=-1
                )
                
                result = {
                    'n_features': k,
                    'features': top_features,
                    'cv_score': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'model_type': model_type,
                    'target_type': target_type,
                    'method': 'importance'
                }
                
                results.append(result)
                print(f"Top {k:2d}: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
                
            except Exception as e:
                print(f"Error with top {k} features: {e}")
    
    if results:
        # Find best
        best_result = max(results, key=lambda x: x['cv_score'])
        print(f"Best: {best_result['n_features']} features, score: {best_result['cv_score']:.4f}")
        return best_result, results
    else:
        return None, []

def run_complete_feature_selection():
    """Run complete feature selection for all models and targets."""
    
    print("COMPREHENSIVE FEATURE SELECTION (FIXED)")
    print("="*80)
    
    # Load data
    df, all_features = load_data()
    print(f"Loaded dataset: {len(df)} samples, {len(all_features)} features")
    print(f"Features: {all_features}")
    
    # Define models and targets to test
    models = ['rf', 'svm', 'xgb']
    targets = ['binary', 'multiclass']
    
    all_results = {}
    
    for target_type in targets:
        if target_type == 'binary':
            target_col = 'binary_target'
        else:
            # Use encoded labels for XGBoost multiclass
            target_col = 'multiclass_target_encoded'
            
        X = df[all_features]
        y = df[target_col]
        
        print(f"\n{'='*80}")
        print(f"TARGET: {target_type.upper()}")
        print(f"Class distribution: {y.value_counts().to_dict()}")
        print(f"{'='*80}")
        
        all_results[target_type] = {}
        
        for model_type in models:
            print(f"\n{'#'*60}")
            print(f"MODEL: {model_type.upper()}")
            print(f"{'#'*60}")
            
            try:
                # Method 1: Importance-based (fast)
                best_importance, all_importance = quick_feature_importance_selection(X, y, model_type, target_type)
                
                if best_importance is not None:
                    # Method 2: Sequential forward selection (more thorough)
                    best_sequential = sequential_feature_selection(X, y, model_type, target_type, direction='forward', max_features=10)
                    
                    # Store results
                    all_results[target_type][model_type] = {
                        'importance_based': best_importance,
                        'sequential': best_sequential,
                        'all_importance_results': all_importance
                    }
                else:
                    print(f"Skipping sequential selection due to importance-based failure")
                    all_results[target_type][model_type] = {'error': 'Importance-based selection failed'}
                
            except Exception as e:
                print(f"Error with {model_type}-{target_type}: {e}")
                all_results[target_type][model_type] = {'error': str(e)}
    
    return all_results

def print_final_summary(results):
    """Print comprehensive summary of all results."""
    
    print(f"\n{'='*80}")
    print("FINAL FEATURE SELECTION SUMMARY")
    print(f"{'='*80}")
    
    for target_type in ['binary', 'multiclass']:
        print(f"\n{target_type.upper()} CLASSIFICATION:")
        print("-" * 40)
        
        for model_type in ['rf', 'svm', 'xgb']:
            if (model_type in results[target_type] and 
                'error' not in results[target_type][model_type] and
                'importance_based' in results[target_type][model_type]):
                
                importance_result = results[target_type][model_type]['importance_based']
                sequential_result = results[target_type][model_type]['sequential']
                
                print(f"\n{model_type.upper()}:")
                print(f"  Importance-based: {importance_result['n_features']} features, Recall={importance_result['cv_score']:.4f}")
                print(f"    Features: {importance_result['features']}")
                print(f"  Sequential:       {sequential_result['n_features']} features, Recall={sequential_result['cv_score']:.4f}")
                print(f"    Features: {sequential_result['features']}")
                
                # Recommend best approach
                if importance_result['cv_score'] > sequential_result['cv_score']:
                    best_method = "Importance-based"
                    best_features = importance_result['features']
                    best_score = importance_result['cv_score']
                else:
                    best_method = "Sequential"
                    best_features = sequential_result['features']
                    best_score = sequential_result['cv_score']
                
                print(f"  → RECOMMENDED: {best_method} ({len(best_features)} features, Recall={best_score:.4f})")
            else:
                error_msg = results[target_type][model_type].get('error', 'Unknown error')
                print(f"\n{model_type.upper()}: ERROR - {error_msg}")

def main():
    """Main execution function."""
    results = run_complete_feature_selection()
    print_final_summary(results)
    
    # Save results to file
    import json
    with open('feature_selection_results_fixed.json', 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(v) for v in obj]
            else:
                return obj
        
        json.dump(convert_types(results), f, indent=2)
    
    print(f"\nResults saved to: feature_selection_results_fixed.json")

if __name__ == "__main__":
    main()