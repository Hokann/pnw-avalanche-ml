"""
Random Forest Model Instantiation for Avalanche Prediction. random state set to 42 for reproducibility.
See pipelines for usage of these models.
"""

from sklearn.ensemble import RandomForestClassifier

def createRFBinary():
    """Random Forest model for binary classification"""
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight={0: 1, 1: 3},  # we consider class 1 (dangerous conditions) more important
        n_jobs=-1
    )

def createRFMulticlass():
    """Random Forest model for multiclass classification"""
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )