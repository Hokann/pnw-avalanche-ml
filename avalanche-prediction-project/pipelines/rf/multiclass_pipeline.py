"""
Random Forest Multiclass Classification Pipeline
Includes sequential feature selection, SMOTE, and hyperparameter tuning, all within cross-validation
"""

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# import random forest model creation function
from models.rf_model import createRFMulticlass

def createPipeline():
    
    # base multiclass RF model
    rf_model = createRFMulticlass()
    
    # Feature selection using SelectFromModel based on RF importance
    feature_selector = SelectFromModel(rf_model, max_features=10)
    
    # SMOTE for class balancing across all danger levels
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    pipeline = ImbPipeline([ # we use imbalanced-learn pipeline because we need to include SMOTE. SKLEARN pipeline does not support this.
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', rf_model)
    ])
    
    return pipeline

def getParamGrid(mode):

    if mode == 'optimal': # best known parameters for multiclass RF
        param_grid = {
            'feature_selection__max_features': [7],
            'classifier__n_estimators': [200],
            'classifier__max_depth': [10],
            'classifier__min_samples_split': [2],
            'classifier__min_samples_leaf': [4],  
            'classifier__max_features': ['sqrt']
        }
    else:
        # Full grid for multiclass exploration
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
    """Optimize pipeline for multiclass danger level prediction"""
    
    pipeline = createPipeline()
    param_grid = getParamGrid(mode=mode)
    
    # Stratified CV to maintain class distribution across danger levels
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Grid search optimizing for macro recall across all danger levels
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='recall_macro',  # Corresponds to the average recall across all danger levels
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_