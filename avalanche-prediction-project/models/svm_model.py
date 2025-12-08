"""
Support Vector Machine (SVM) Model Instantiation for Avalanche Prediction.
Class weights set to 'balanced' to handle class imbalance. probability=True to enable probability estimates.
"""

from sklearn.svm import SVC

def createSVMBinary():
    """Support Vector Machine (SVM) model for binary classification"""
    return SVC(
        random_state=42,
        probability=True,
        class_weight='balanced'
    )

def createSVMMulticlass():
    """Support Vector Machine (SVM) model for multiclass classification"""
    return SVC(
        random_state=42,
        probability=True,
        class_weight='balanced',
        decision_function_shape='ovr' # this makes SVM handle multiclass with one-vs-rest strategy
    )