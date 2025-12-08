#!/usr/bin/env python3
"""
Comprehensive Baseline Model Comparison
Systematic evaluation across datasets, algorithms, sampling strategies, and classification types
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def load_single_elevation_data():
    """Load upper elevation data only"""
    df = pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_upper_training2.csv')
    
    # Original SNOTEL features
    features = [
        'weather_WTEQ.I-1 (in)',
        'weather_PREC.I-1 (in)', 
        'weather_TOBS.I-1 (degC)',
        'weather_TMAX.D-1 (degC)',
        'weather_TMIN.D-1 (degC)',
        'weather_TAVG.D-1 (degC)',
        'weather_SNWD.I-1 (in)'
    ]
    
    # Targets
    df['binary_target'] = (df['danger_level_lower'] >= 3).astype(int)
    multiclass_target = df['danger_level_lower'].copy()
    
    # Remove level 5 for multiclass (too rare)
    valid_multiclass = multiclass_target != 5
    
    return df[valid_multiclass], features, 'binary_target', 'danger_level_lower'

def load_combined_elevation_data():
    """Load and combine all elevation data"""
    # Load all three datasets
    lower_df = pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_lower_training.csv')
    middle_df = pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_middle_training.csv')
    upper_df = pd.read_csv('/Users/hokangillot/dev/pnw-avalanche-ml/data/westslopesnorth_upper_training2.csv')
    
    # Add elevation feature
    lower_df['elevation_numeric'] = 1
    middle_df['elevation_numeric'] = 2  
    upper_df['elevation_numeric'] = 3
    
    # Combine
    df = pd.concat([lower_df, middle_df, upper_df], ignore_index=True)
    
    # Features including elevation
    features = [
        'weather_WTEQ.I-1 (in)',
        'weather_PREC.I-1 (in)', 
        'weather_TOBS.I-1 (degC)',
        'weather_TMAX.D-1 (degC)',
        'weather_TMIN.D-1 (degC)',
        'weather_TAVG.D-1 (degC)',
        'weather_SNWD.I-1 (in)',
        'elevation_numeric'
    ]
    
    # Targets
    df['binary_target'] = (df['danger_level_lower'] >= 3).astype(int)
    multiclass_target = df['danger_level_lower'].copy()
    
    # Remove level 5 for multiclass (too rare)
    valid_multiclass = multiclass_target != 5
    
    return df[valid_multiclass], features, 'binary_target', 'danger_level_lower'

def prepare_data(df, features, target):
    """Prepare features and target"""
    X = df[features].copy()
    y = df[target].copy()
    
    # Handle non-numeric and missing values
    X = X.select_dtypes(include=[np.number]).fillna(0)
    
    return X, y

def get_baseline_models():
    """Get baseline models with default/simple parameters"""
    return {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(random_state=42, kernel='rbf', probability=True),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
    }

def apply_sampling_strategy(X_train, y_train, strategy):
    """Apply sampling strategy"""
    if strategy == 'SMOTE':
        min_class_size = pd.Series(y_train).value_counts().min()
        if min_class_size >= 2:
            k_neighbors = min(5, min_class_size - 1)
            sampler = SMOTE(random_state=42, k_neighbors=k_neighbors)
            return sampler.fit_resample(X_train, y_train)
        else:
            return X_train, y_train
    elif strategy == 'Undersampling':
        sampler = RandomUnderSampler(random_state=42)
        return sampler.fit_resample(X_train, y_train)
    else:  # No sampling
        return X_train, y_train

def evaluate_model(model, X_train, X_test, y_train, y_test, is_multiclass=False):
    """Evaluate model performance"""
    # Fit model
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Basic metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    if is_multiclass:
        # Multiclass metrics
        precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        # Dangerous class performance (levels 3-4 vs 1-2)
        y_test_binary = (y_test >= 3).astype(int)
        y_pred_binary = (y_pred >= 3).astype(int)
        dangerous_recall = recall_score(y_test_binary, y_pred_binary, zero_division=0)
    else:
        # Binary metrics
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        dangerous_recall = recall  # Same as overall recall for binary
    
    # Cross-validation
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'dangerous_recall': dangerous_recall,
        'cv_accuracy_mean': cv_accuracy.mean(),
        'cv_accuracy_std': cv_accuracy.std()
    }

def run_comprehensive_experiment():
    """Run comprehensive baseline comparison"""
    print("="*80)
    print("COMPREHENSIVE BASELINE MODEL COMPARISON")
    print("Systematic evaluation across all dimensions")
    print("="*80)
    
    # Load datasets
    print("Loading datasets...")
    single_df, single_features, binary_target, multiclass_target = load_single_elevation_data()
    combined_df, combined_features, _, _ = load_combined_elevation_data()
    
    print(f"Single elevation dataset: {len(single_df)} samples, {len(single_features)} features")
    print(f"Combined elevation dataset: {len(combined_df)} samples, {len(combined_features)} features")
    
    datasets = [
        ('Single Elevation', single_df, single_features),
        ('Combined Elevation', combined_df, combined_features)
    ]
    
    # Algorithms
    algorithms = get_baseline_models()
    
    # Sampling strategies
    sampling_strategies = ['SMOTE', 'Undersampling']
    
    # Classification types
    classification_types = ['Binary', 'Multiclass']
    
    all_results = []
    
    for dataset_name, df, features in datasets:
        print(f"\n{'='*60}")
        print(f"DATASET: {dataset_name}")
        print(f"{'='*60}")
        
        for class_type in classification_types:
            print(f"\nClassification: {class_type}")
            print("-" * 40)
            
            # Prepare target
            if class_type == 'Binary':
                target = binary_target
                is_multiclass = False
            else:
                target = multiclass_target
                is_multiclass = True
            
            # Prepare data
            X, y = prepare_data(df, features, target)
            
            # Show class distribution
            if class_type == 'Binary':
                dist = y.value_counts().sort_index()
                print(f"Class distribution: Safe={dist[0]}, Dangerous={dist[1]}")
            else:
                dist = y.value_counts().sort_index()
                print(f"Class distribution: {dict(dist)}")
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            for sampling in sampling_strategies:
                print(f"\n  Sampling: {sampling}")
                
                # Apply sampling
                X_train_sampled, y_train_sampled = apply_sampling_strategy(
                    X_train_scaled, y_train, sampling
                )
                
                print(f"    Training samples: {len(y_train_sampled)}")
                
                for alg_name, model in algorithms.items():
                    try:
                        # Evaluate model
                        metrics = evaluate_model(
                            model, X_train_sampled, X_test_scaled, 
                            y_train_sampled, y_test, is_multiclass
                        )
                        
                        # Store results
                        result = {
                            'dataset': dataset_name,
                            'classification': class_type,
                            'sampling': sampling,
                            'algorithm': alg_name,
                            'n_features': len(features),
                            'training_samples': len(y_train_sampled),
                            **metrics
                        }
                        all_results.append(result)
                        
                        # Print summary
                        print(f"    {alg_name:18s}: Acc={metrics['accuracy']:.3f}, "
                              f"DangRec={metrics['dangerous_recall']:.3f}, "
                              f"F1={metrics['f1']:.3f}")
                        
                    except Exception as e:
                        print(f"    {alg_name:18s}: ERROR - {str(e)}")
                        continue
    
    return all_results

def analyze_results(results):
    """Analyze and present results"""
    results_df = pd.DataFrame(results)
    
    # Round numeric columns
    numeric_cols = ['accuracy', 'precision', 'recall', 'f1', 'dangerous_recall', 
                   'cv_accuracy_mean', 'cv_accuracy_std']
    results_df[numeric_cols] = results_df[numeric_cols].round(4)
    
    print(f"\n{'='*80}")
    print("COMPREHENSIVE RESULTS ANALYSIS")
    print("="*80)
    
    # 1. Binary Classification Focus (most important for safety)
    print(f"\n1. BINARY CLASSIFICATION RESULTS (Safe vs Dangerous)")
    print("-" * 60)
    
    binary_results = results_df[results_df['classification'] == 'Binary'].copy()
    binary_summary = binary_results.groupby(['dataset', 'algorithm', 'sampling']).agg({
        'accuracy': 'mean',
        'dangerous_recall': 'mean',
        'f1': 'mean'
    }).round(3)
    
    print("Binary Classification Summary (Dangerous Recall Focus):")
    best_binary = binary_results.loc[binary_results['dangerous_recall'].idxmax()]
    print(f"Best Performance: {best_binary['dangerous_recall']:.1%} dangerous recall")
    print(f"  Algorithm: {best_binary['algorithm']}")
    print(f"  Dataset: {best_binary['dataset']}")
    print(f"  Sampling: {best_binary['sampling']}")
    print(f"  Accuracy: {best_binary['accuracy']:.1%}")
    
    # Top 5 binary models
    top_binary = binary_results.nlargest(5, 'dangerous_recall')
    print(f"\nTop 5 Binary Models (by Dangerous Recall):")
    for i, (_, row) in enumerate(top_binary.iterrows()):
        print(f"{i+1}. {row['algorithm']} ({row['dataset']}, {row['sampling']}): "
              f"{row['dangerous_recall']:.1%} recall, {row['accuracy']:.1%} accuracy")
    
    # 2. Algorithm Comparison
    print(f"\n2. ALGORITHM PERFORMANCE COMPARISON")
    print("-" * 60)
    
    # Average performance by algorithm across all conditions
    alg_performance = results_df.groupby('algorithm').agg({
        'accuracy': 'mean',
        'dangerous_recall': 'mean',
        'f1': 'mean',
        'cv_accuracy_std': 'mean'  # Stability
    }).round(3)
    
    alg_performance['overall_score'] = (
        alg_performance['dangerous_recall'] * 0.5 +  # Weight safety most
        alg_performance['accuracy'] * 0.3 +
        alg_performance['f1'] * 0.2
    )
    
    alg_ranked = alg_performance.sort_values('overall_score', ascending=False)
    print("Algorithm Ranking (weighted by dangerous recall):")
    for i, (alg, metrics) in enumerate(alg_ranked.iterrows()):
        print(f"{i+1}. {alg:18s}: Score={metrics['overall_score']:.3f} "
              f"(DangRec={metrics['dangerous_recall']:.3f}, "
              f"Acc={metrics['accuracy']:.3f})")
    
    # 3. Dataset Impact
    print(f"\n3. DATASET IMPACT ANALYSIS")
    print("-" * 60)
    
    dataset_comparison = results_df.groupby('dataset').agg({
        'accuracy': 'mean',
        'dangerous_recall': 'mean',
        'f1': 'mean'
    }).round(3)
    
    print("Single vs Combined Elevation Performance:")
    for dataset, metrics in dataset_comparison.iterrows():
        print(f"{dataset:18s}: DangRec={metrics['dangerous_recall']:.3f}, "
              f"Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}")
    
    # 4. Sampling Strategy Impact
    print(f"\n4. SAMPLING STRATEGY ANALYSIS")
    print("-" * 60)
    
    sampling_comparison = results_df.groupby('sampling').agg({
        'accuracy': 'mean',
        'dangerous_recall': 'mean',
        'f1': 'mean'
    }).round(3)
    
    print("SMOTE vs Undersampling Performance:")
    for sampling, metrics in sampling_comparison.iterrows():
        print(f"{sampling:12s}: DangRec={metrics['dangerous_recall']:.3f}, "
              f"Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}")
    
    # 5. Binary vs Multiclass
    print(f"\n5. BINARY vs MULTICLASS COMPARISON")
    print("-" * 60)
    
    classification_comparison = results_df.groupby('classification').agg({
        'accuracy': 'mean',
        'dangerous_recall': 'mean',
        'f1': 'mean'
    }).round(3)
    
    print("Binary vs Multiclass Performance:")
    for class_type, metrics in classification_comparison.iterrows():
        print(f"{class_type:12s}: DangRec={metrics['dangerous_recall']:.3f}, "
              f"Acc={metrics['accuracy']:.3f}, F1={metrics['f1']:.3f}")
    
    return results_df, best_binary

def main():
    """Main execution"""
    # Run comprehensive experiment
    results = run_comprehensive_experiment()
    
    # Analyze results
    results_df, best_model = analyze_results(results)
    
    # Save detailed results
    output_file = '/Users/hokangillot/dev/pnw-avalanche-ml/results/comprehensive_baseline_results.csv'
    results_df.to_csv(output_file, index=False)
    
    # Final recommendations
    print(f"\n{'='*80}")
    print("METHODOLOGY RECOMMENDATIONS")
    print("="*80)
    
    print(f"\nBASED ON BASELINE COMPARISON:")
    print(f"1. BEST ALGORITHM: {best_model['algorithm']}")
    print(f"   • Achieved {best_model['dangerous_recall']:.1%} dangerous recall")
    print(f"   • {best_model['accuracy']:.1%} overall accuracy")
    print(f"   • Dataset: {best_model['dataset']}")
    print(f"   • Sampling: {best_model['sampling']}")
    
    print(f"\n2. NEXT STEP: OPTIMIZE {best_model['algorithm'].upper()}")
    print(f"   • Focus hyperparameter tuning on best performing algorithm")
    print(f"   • Use {best_model['dataset']} dataset with {best_model['sampling']} sampling")
    print(f"   • Target improvement beyond {best_model['dangerous_recall']:.1%} baseline")
    
    print(f"\n3. PAPER STRUCTURE:")
    print(f"   • Present baseline comparison results")
    print(f"   • Justify algorithm selection based on performance")
    print(f"   • Show optimization of selected algorithm")
    print(f"   • Compare final optimized model to baselines")
    
    print(f"\nDetailed results saved to: {output_file}")
    print("="*80)

if __name__ == "__main__":
    main()