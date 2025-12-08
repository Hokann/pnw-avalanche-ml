"""
XGBoost Binary Classification Pipeline
Includes tree-based feature selection, SMOTE, and hyperparameter tuning, all within cross-validation
"""

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# import XGBoost model creation function
from models.xgb_model import createXGBBinary

def createPipeline():
    
    # base XGB model
    xgb_model = createXGBBinary()
    
    # For feature selection, we can use ExtraTrees rather than RF since we're training XGB.
    # Extra Trees is similar to RF but uses random thresholds for splits, which can lead to more diverse trees.
    feature_selector = SelectFromModel(
        ExtraTreesClassifier(n_estimators=50, random_state=42), 
        max_features=10
    )
    
    # SMOTE for class balancing
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', xgb_model)
    ])
    
    return pipeline

def getParamGrid(mode):

    if mode == 'optimal': # best known XGB parameters for binary classification (after thorough experimentation)
        param_grid = {
            'feature_selection__max_features': [5],
            'classifier__n_estimators': [200],
            'classifier__max_depth': [3],
            'classifier__learning_rate': [0.2],
            'classifier__subsample': [0.9],
            'classifier__colsample_bytree': [0.8]
        }
    else:
        # Full exploration grid for XGB
        param_grid = {
            'feature_selection__max_features': [5, 7, 10],
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [3, 5, 7],
            'classifier__learning_rate': [0.01, 0.1, 0.2],
            'classifier__subsample': [0.8, 0.9, 1.0],
            'classifier__colsample_bytree': [0.8, 0.9, 1.0]
        }
    
    return param_grid

def optimizePipeline(X_train, y_train, mode):
    """Optimize XGBoost pipeline for binary avalanche danger prediction"""
    
    pipeline = createPipeline()
    param_grid = getParamGrid(mode=mode)
    
    # Stratified CV to maintain class distribution
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Grid search optimizing for dangerous class recall
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='recall',  # optimize for recall of the dangerous class (minimize false negatives)
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_