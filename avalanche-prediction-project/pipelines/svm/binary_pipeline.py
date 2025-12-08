"""
SVM Binary Classification Pipeline
Includes a statistical feature selection, SMOTE, and hyperparameter tuning, all within cross-validation
"""

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

# import SVM model creation function
from models.svm_model import createSVMBinary

def createPipeline():
    
    # base SVM model
    svm_model = createSVMBinary()
    
    # Since we cannot use RF feature importance here, we decide to use SelectKBest with f_classif
    # f_classif is ANOVA F-value between label/feature for classification tasks.
    # THis is a statistical feature selection that works well with scaled features
    feature_selector = SelectKBest(score_func=f_classif, k=10) # k=10 features
    
    # SMOTE for class balancing
    smote = SMOTE(random_state=42, k_neighbors=5)
    
    # Create pipeline (scaling is important here for SVM, which is sensitive to feature scales (was not the case for tree-based models))
    pipeline = ImbPipeline([
        ('scaler', StandardScaler()),
        ('feature_selection', feature_selector),
        ('smote', smote),
        ('classifier', svm_model)
    ])
    
    return pipeline

def getParamGrid(mode):

    if mode == 'optimal': # best known SVM parameters for binary classification
        param_grid = {
            'feature_selection__k': [7],
            'classifier__C': [1],
            'classifier__gamma': [1],
            'classifier__kernel': ['rbf']
        }
    else:
        # Full grid with both RBF and linear kernels
        param_grid = [
            {
                'feature_selection__k': [5, 7, 10],
                'classifier__C': [0.1, 1, 10, 100],
                'classifier__gamma': ['scale', 0.01, 0.1, 1],
                'classifier__kernel': ['rbf']
            },
            {
                'feature_selection__k': [5, 7, 10],
                'classifier__C': [0.1, 1, 10],
                'classifier__kernel': ['linear']
            }
        ]
    
    return param_grid

def optimizePipeline(X_train, y_train, mode):
    """Optimize SVM pipeline for binary avalanche danger prediction"""
    
    pipeline = createPipeline()
    param_grid = getParamGrid(mode=mode)
    
    # Stratified CV to maintain class proportions
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Grid search optimizing for dangerous class recall
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring='recall',  # Focus on dangerous condition detection (minimize false negativew, aka maximize recall)
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best parameters: {grid_search.best_params_}")
    
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_