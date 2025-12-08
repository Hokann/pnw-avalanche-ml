"""
SVM Multiclass Classification Pipeline
Includes statistical feature selection, SMOTE, and hyperparameter tuning, all within cross-validation
"""

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# import SVM model creation function
from models.svm_model import createSVMMulticlass

def createPipeline():
    
    # Create base SVM model configured for multiclass
    svm_model = createSVMMulticlass()
    
    # Feature selection for multiclass SVM, same reasons as binary case
    feature_selector = SelectKBest(score_func=f_classif, k=10)
    
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    # Pipeline with scaling (needed for svm)
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', svm_model)
    ])
    
    return pipeline

def getParamGrid(mode):

    if mode == 'optimal': # best known parameters for multiclass SVM
        param_grid = {
            'feature_selection__k': [10],
            'classifier__C': [100],
            'classifier__gamma': [0.1],
            'classifier__kernel': ['rbf']
        }
    else:
        # Full exploration grid for multiclass
        param_grid = [
            {
                'feature_selection__k': [5, 7, 10],
                'classifier__C': [0.1, 1, 10, 100],
                'classifier__gamma': ['scale', 0.01, 0.1, 1],
                'classifier__kernel': ['rbf'] # rbf kernel to consider non-linear decision boundaries
            },
            {
                'feature_selection__k': [5, 7, 10],
                'classifier__C': [0.1, 1, 10],
                'classifier__kernel': ['linear'] # linear kernel for faster training and simpler decision boundaries, but most likely less accurate
            }
        ]
    
    return param_grid

def optimizePipeline(X_train, y_train, mode):
    """Optimize SVM pipeline for multiclass avalanche danger prediction"""
    
    pipeline = createPipeline()
    param_grid = getParamGrid(mode=mode)
    
    # Stratified CV to preserve class distribution across danger levels
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Grid search optimizing for macro recall across all classes
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='recall_macro',  # corresponds to the verage recall across all danger levels
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_