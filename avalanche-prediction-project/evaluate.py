"""
Final Evaluation script for all avalanche prediction models
We perform 6 total evaluations: 3 models (SVM, RF, XGB), each with 2 problems (binary, multiclass)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import sys
import os
import warnings
from datetime import datetime

# Suppress warnings (such as deprecation warnings in sklearn) for clean outputs
warnings.filterwarnings('ignore')

from utils.data_loader import loadDataset # import data loading function

# Pipeline imports
from pipelines.svm.binary_pipeline import optimizePipeline as svmBinaryOptimize
from pipelines.svm.multiclass_pipeline import optimizePipeline as svmMulticlassOptimize
from pipelines.rf.binary_pipeline import optimizePipeline as rfBinaryOptimize
from pipelines.rf.multiclass_pipeline import optimizePipeline as rfMulticlassOptimize
from pipelines.xgb.binary_pipeline import optimizePipeline as xgbBinaryOptimize
from pipelines.xgb.multiclass_pipeline import optimizePipeline as xgbMulticlassOptimize

def evaluateModel(model_name, problem_type, X_train, X_test, y_train, y_test, features, mode):
    """Run complete evaluation for a single model-problem combination"""
        
    # Map to correct optimization function
    optimizeFunctions = {
        ('SVM', 'binary'): svmBinaryOptimize,
        ('SVM', 'multiclass'): svmMulticlassOptimize,
        ('RF', 'binary'): rfBinaryOptimize,
        ('RF', 'multiclass'): rfMulticlassOptimize,
        ('XGB', 'binary'): xgbBinaryOptimize,
        ('XGB', 'multiclass'): xgbMulticlassOptimize
    }
    
    optimizeFunction = optimizeFunctions[(model_name, problem_type)] # pick the one we need here
    pipeline, params, cv_score = optimizeFunction(X_train, y_train, mode)
    
    # Use pipeline created earlier to fit and predict on test set
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    # Calculate accuracy, precision, recall, f1-score
    accuracy = accuracy_score(y_test, y_pred)
    if problem_type == 'binary': 
        target_names = ['Safe', 'Dangerous']
        cv_scoring_metric = 'Dangerous Recall' # binary CV was optimized for recall
        # For binary, get metrics for the positive class (Dangerous = class 1), since we want to minimize false negatives, i.e., maximize recall for Dangerous class
        precision = precision_score(y_test, y_pred, pos_label=1)
        recall = recall_score(y_test, y_pred, pos_label=1)
        f1 = f1_score(y_test, y_pred, pos_label=1)
    else: # in multiclass, we need to use macro averaging
        target_names = ['Low (1)', 'Moderate (2)', 'Considerable (3)', 'High (4)']
        cv_scoring_metric = 'Macro Recall' # multiclass CV was optimized for macro recall
        precision = precision_score(y_test, y_pred, average='macro')
        recall = recall_score(y_test, y_pred, average='macro')
        f1 = f1_score(y_test, y_pred, average='macro')
    
    print(f"Best CV Train {cv_scoring_metric}: {cv_score:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test Recall: {recall:.4f}")
    print(f"Test F1-Score: {f1:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Get selected features from feature selection pipeline step
    selected_features = pipeline.named_steps['feature_selection'].get_support()
    selected_feature_names = [features[i] for i, selected in enumerate(selected_features) if selected]
    
    # Return results dictionary
    return {
        'model': f"{model_name}_{problem_type}",
        'cv_score': cv_score,
        'test_accuracy': accuracy,
        'test_precision': precision,
        'test_recall': recall,
        'test_f1_score': f1,
        'n_features_selected': len(selected_feature_names),
        'selected_features': ', '.join(selected_feature_names),
        'best_params': str(params)
    }

def main():    
    
    # 1. load data
    df, features, binary_target, multiclass_target = loadDataset()
    print(f"\nDataset of: {len(df)} samples, {len(features)} features")
    
    # 2. Prepare data for training/testing, for both binary and multiclass tasks
    X = df[features].fillna(df[features].median())
    y_binary = df[binary_target]; y_multiclass = df[multiclass_target]
    # 80/20 train-test splits (random state set to 42 for reproducibility)
    X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X, y_multiclass, test_size=0.2, random_state=42, stratify=y_multiclass
    )
    print(f"\nTrain-Test split: {len(X_train_bin)}/{len(X_test_bin)} samples")
    
    # 3. Run evaluations of model-problem combinations
    all_results = [] # to store results of all evaluations
    models = ['RF', 'SVM', 'XGB']
    problems = [
        ('binary', X_train_bin, X_test_bin, y_train_bin, y_test_bin),
        ('multiclass', X_train_multi, X_test_multi, y_train_multi, y_test_multi)
    ]
    for model_name in models:
        for problem_type, X_train, X_test, y_train, y_test in problems:
            print(f"\nEvaluating: {model_name} | Problem: {problem_type}")
            try:
                # evaluate speicfic model-problem combo, feature data split in train/test, and labels split and corresponding to their problem type
                results = evaluateModel(
                    model_name, problem_type, X_train, X_test, y_train, y_test, 
                    features, mode='optimal'  # Use optimal params for final evaluation
                )
                all_results.append(results)
            except Exception as e:
                print(f"ERROR in {model_name} {problem_type}: {e}")
                continue
    
    # 4. Save all results to CSV
    if all_results:
        results_df = pd.DataFrame(all_results)
        output_file = f"results/model_evaluations_from_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv" # timestamped so we don't overwrite and can compare evaluation runs
        results_df.to_csv(output_file, index=False)
        
        # Print a summary table of the main evaluation results
        print("Summary:")
        print(results_df[['model', 'cv_score', 'test_accuracy', 'test_precision', 'test_recall', 'test_f1_score']].round(4))

if __name__ == "__main__":
    main()