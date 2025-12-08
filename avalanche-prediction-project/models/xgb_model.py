"""
XGBoost Model Instantiation for Avalanche Prediction. n_jobs = -1 is to enable parallel processing.
"""

from xgboost import XGBClassifier

def createXGBBinary():
    """XGBoost model for binary classification"""
    return XGBClassifier(
        random_state=42,
        eval_metric='logloss', # logloss used for binary classification
        n_jobs=-1
    )

def createXGBMulticlass():
    """XGBoost model for multiclass classification"""
    return XGBClassifier(
        random_state=42,
        eval_metric='mlogloss', # mlogloss used for multiclass classification
        n_jobs=-1,
        objective='multi:softprob' # objective set for multiclass
    )