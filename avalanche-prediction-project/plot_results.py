"""
Plotting script for avalanche prediction results. These figures are used in the final term paper.
Generates: ROC curves, Precision-Recall curves, Confusion Matrices, Feature Importance plots, and Per-Class Recall histogram.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report
import sys
import os

from utils.data_loader import loadDataset
from pipelines.rf.binary_pipeline import optimizePipeline as rfBinaryOptimize
from pipelines.rf.multiclass_pipeline import optimizePipeline as rfMulticlassOptimize
from pipelines.svm.binary_pipeline import optimizePipeline as svmBinaryOptimize
from pipelines.svm.multiclass_pipeline import optimizePipeline as svmMulticlassOptimize
from pipelines.xgb.binary_pipeline import optimizePipeline as xgbBinaryOptimize
from pipelines.xgb.multiclass_pipeline import optimizePipeline as xgbMulticlassOptimize

def prepareData():
    # Load data
    df, features, binary_target, multiclass_target = loadDataset()
    
    # Just like in envaluate.py, we prepare train-test splits for both binary and multiclass problems
    X = df[features].fillna(df[features].median())
    y_binary = df[binary_target]; y_multiclass = df[multiclass_target]
    # Train-test splits (same as evaluation)
    X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X, y_multiclass, test_size=0.2, random_state=42, stratify=y_multiclass
    )
    
    return {
        'binary': (X_train_bin, X_test_bin, y_train_bin, y_test_bin),
        'multiclass': (X_train_multi, X_test_multi, y_train_multi, y_test_multi),
        'features': features
    }

def trainModels(data):
    """Train all models and returns the optimized pipelines. We use the optimal mode for all to minimize tuning time."""

    # We're only interested in the training data here to train the models in the pipelines. Prediction/evaluation is done when plotting.
    X_train_bin, _, y_train_bin, _ = data['binary']
    X_train_multi, _, y_train_multi, _ = data['multiclass']
        
    # Train binary models. We're only interested in the optimized pipelines here.
    rf_binary, _, _ = rfBinaryOptimize(X_train_bin, y_train_bin, 'optimal')
    svm_binary, _, _ = svmBinaryOptimize(X_train_bin, y_train_bin, 'optimal')
    xgb_binary, _, _ = xgbBinaryOptimize(X_train_bin, y_train_bin, 'optimal')
    
    # Train multiclass models. We're only interested in the optimized pipelines here.
    rf_multiclass, _, _ = rfMulticlassOptimize(X_train_multi, y_train_multi, 'optimal')
    svm_multiclass, _, _ = svmMulticlassOptimize(X_train_multi, y_train_multi, 'optimal')
    xgb_multiclass, _, _ = xgbMulticlassOptimize(X_train_multi, y_train_multi, 'optimal')
    
    return {
        'binary': {'RF': rf_binary, 'SVM': svm_binary, 'XGB': xgb_binary},
        'multiclass': {'RF': rf_multiclass, 'SVM': svm_multiclass, 'XGB': xgb_multiclass}
    }


# Plotting starts here
model_colors = {'RF': 'blue', 'SVM': 'green', 'XGB': 'red'}


def plotROC(models, data):
    """Plot ROC-AUC curves for binary classification"""
    _, X_test_bin, _, y_test_bin = data['binary'] # only interested in test data here
    
    plt.figure(figsize=(10, 8))
    
    for model_name, pipeline in models['binary'].items():

        # Get probabilities, and calculate ROC curve and AUC
        y_proba = pipeline.predict_proba(X_test_bin)[:, 1]
        fpr, tpr, _ = roc_curve(y_test_bin, y_proba)
        roc_auc = auc(fpr, tpr)
        
        # Plot with model color
        plt.plot(fpr, tpr, color=model_colors[model_name], lw=3, 
                label=f'{model_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', alpha=0.8) # Plot diagonal reference line, of a random/noskill classifier
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('ROC Curves - Binary Avalanche Danger Classification', fontsize=16, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/roc_curves_binary.png', dpi=300, bbox_inches='tight')

def plotPrecisionRecall(models, data):
    """Plot Precision-Recall curves for binary classification"""
    _, X_test_bin, _, y_test_bin = data['binary'] # only interested in test data here
    
    plt.figure(figsize=(10, 8))
    
    for model_name, pipeline in models['binary'].items():

        # Get probabilities, and calculate Precision-Recall curve and AUC
        y_proba = pipeline.predict_proba(X_test_bin)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test_bin, y_proba)
        pr_auc = auc(recall, precision)
        
        # Plot
        plt.plot(recall, precision, color=model_colors[model_name], lw=3,
                label=f'{model_name} (AUC = {pr_auc:.3f})')
    
    # baseline is the ratio of positive samples in the test set, aka the no-skill classifier
    baseline = np.sum(y_test_bin) / len(y_test_bin)
    plt.axhline(y=baseline, color='gray', linestyle='--', lw=2, alpha=0.8,
                label=f'No Skill ({baseline:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.title('Precision-Recall Curves - Binary Avalanche Danger Classification', fontsize=16, fontweight='bold')
    plt.legend(loc="lower left", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/precision_recall_curves.png', dpi=300, bbox_inches='tight') # use 300 dpi for better quality

def plotConfusionMatrices(models, data):
    """Plot confusion matrices: 3 models x 2 problems  = 6 total subplots."""
    _, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    model_names = ['RF', 'SVM', 'XGB']
    problems = ['binary', 'multiclass']
    
    for row, problem in enumerate(problems): # go over binary, then multiclass problems
        _, X_test, _, y_test = data[problem] # only need test data here
        for col, model_name in enumerate(model_names): # for each problem, go over RF, SVM, XGB models
            # Get predictions and confusion matrix
            pipeline = models[problem][model_name]
            y_pred = pipeline.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)
            
            # Set labels and titles based on problem type
            if problem == 'binary':
                labels = ['Safe', 'Dangerous']
                title = f'{model_name} for Binary Classification'
            else:
                labels = ['Low', 'Moderate', 'Considerable', 'High']
                title = f'{model_name} for Multiclass Classification'
            
            ax = axes[row, col] # choose subplot
            # heatmap for confusion matrix
            sns.heatmap(cm, annot=True, fmt='d', cmap='viridis', 
                       xticklabels=labels, yticklabels=labels, ax=ax,
                       cbar=True if col == 2 else False)  # Only rightmost needs colorbar since we're fitting all in one figure
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.set_xlabel('Predicted', fontsize=12)
            ax.set_ylabel('Actual', fontsize=12)
    
    plt.suptitle('Confusion Matrices - Avalanche Danger Prediction Models', 
                 fontsize=18, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('plots/confusion_matrices.png', dpi=300, bbox_inches='tight')

def plotFeatureImportance(models, data):

    """Plot feature importance for Random Forest binary model, the best performing binary model."""
    rf_pipeline = models['binary']['RF']
    features = data['features']
    
    # Get selected features and their importance
    selected_features = rf_pipeline.named_steps['feature_selection'].get_support()
    selected_feature_names = [features[i] for i, selected in enumerate(selected_features) if selected]
    feature_importance = rf_pipeline.named_steps['classifier'].feature_importances_
    
    # Create dataframe for plotting
    importance_df = pd.DataFrame({
        'feature': selected_feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=True)  # Ascending for horizontal bar
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(importance_df['feature'], importance_df['importance'],  # plot horizontal bars
                   color='lightpink', alpha=0.8)
    
    # Add value labels on the bars
    for i, (bar, value) in enumerate(zip(bars, importance_df['importance'])):
        plt.text(value, bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', va='center', fontsize=11, fontweight='bold')
    
    plt.xlabel('Feature Importance Score', fontsize=14)
    plt.ylabel('Features', fontsize=14)
    plt.title('Feature Importance - Random Forest Binary Classification', 
              fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/feature_importance_rf.png', dpi=300, bbox_inches='tight')


def plotRFMulticlassRecall(models, data):
    """Plot per-class recall histogram for RF multiclass model, the best performing multiclass model."""
    _, X_test_multi, _, y_test_multi = data['multiclass']
    
    # Get RF multiclass predictions
    rf_pipeline = models['multiclass']['RF']
    y_pred = rf_pipeline.predict(X_test_multi)
    
    # Get per-class recall values
    report = classification_report(y_test_multi, y_pred, output_dict=True)
    
    # Extract recall for each class (0, 1, 2, 3 -> Level 1, 2, 3, 4)
    class_recalls = []
    class_labels = ['Level 1\n(Low)', 'Level 2\n(Moderate)', 'Level 3\n(Considerable)', 'Level 4\n(High)']
    colors = ['#2E7D32', '#FBC02D', '#FF8F00', '#C62828']  # green, yellow, orange, red for each level
    
    for i in range(4): # for all classes, extract recall
        class_recalls.append(report[str(i)]['recall']) 
    
    # vertical bar histogram
    plt.figure(figsize=(12, 8))
    bars = plt.bar(class_labels, class_recalls, color=colors, alpha=0.8, linewidth=1.5)
    
    # Add recall values on top of bars
    for bar, recall in zip(bars, class_recalls):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{recall:.1%}', ha='center', va='bottom', fontsize=14, fontweight='bold')
    
    plt.ylim(0, 1.0)
    plt.ylabel('Recall', fontsize=14)
    plt.xlabel('Avalanche Danger Level', fontsize=14)
    plt.title('Per-Class Recall for Random Forest Multiclass Model', 
              fontsize=16, fontweight='bold')    
    plt.tight_layout()
    plt.savefig('plots/rf_multiclass_per_class_recall.png', dpi=300, bbox_inches='tight')


# Load and prepare data
data = prepareData()
models = trainModels(data)

# plots for all models
plotROC(models, data)
plotPrecisionRecall(models, data)
plotConfusionMatrices(models, data)

# individual model plots
plotFeatureImportance(models, data)
plotRFMulticlassRecall(models, data)

print("All plots saved to 'plots/' directory")