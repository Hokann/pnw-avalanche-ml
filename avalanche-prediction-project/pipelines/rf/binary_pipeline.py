"""
Random Forest Binary Classification Pipeline
Includes sequential feature selection, SMOTE, and hyperparameter tuning, all within cross-validation
"""

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import sys
import os

# import random forest model creation function. If function not found, add model path to sys.path
from models.rf_model import createRFBinary

def createPipeline():
    
    # Create base RF model
    rf_model = createRFBinary()
    
    # First, we find the best subset of features with feature selection.
    # We decide to use SelectFromModel which selects based on feature importance (which is what RF does inherently)
    feature_selector = SelectFromModel(rf_model, max_features=10)
    
    # Employ SMOTE for class balancing, we keep default parameters
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    # Create pipeline that includes scaling, feature selection, SMOTE, and the RF classifier
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', rf_model)
    ])
    
    return pipeline

def getParamGrid(mode):

    if mode == 'optimal': # this mode represents the best known parameters found through repeated experimentations.
         # We'll use these by default to avoid long tuning times
        param_grid = {
            'feature_selection__max_features': [5],
            'classifier__n_estimators': [500],
            'classifier__max_depth': [15],
            'classifier__min_samples_split': [2],
            'classifier__min_samples_leaf': [6],  
            'classifier__max_features': [None]
        }
    else:
        # Full grid for exploration and finding optimal parameters, either for new datasets, or with different scoring metrics
        param_grid = {
            'feature_selection__max_features': [5, 7, 10],
            'classifier__n_estimators': [200, 300, 500],
            'classifier__max_depth': [10, 15, 20],
            'classifier__min_samples_split': [2, 5],
            'classifier__min_samples_leaf': [2, 4, 6],
            'classifier__max_features': ['sqrt', None]
        }
    
    return param_grid

def optimizePipeline(X_train, y_train, mode):
    """We optimize the pipeline with GridSearchCV, an exhaustive search over the specified param grid."""
    
    # Create pipeline
    pipeline = createPipeline()
    
    # Get parameter grid
    param_grid = getParamGrid(mode=mode)
    
    # Cross-validation strategy. We use stratified k-fold to maintain class distribution
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Grid search optimizing for dangerous recall
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='recall',  # Optimize for dangerous class recall
        n_jobs=-1,
        verbose=1 # if we want descriptions of progress between folds
    )
    
    grid_search.fit(X_train, y_train) # Fit to find the best parameters
    print(f"Best parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_