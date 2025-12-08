# Machine Learning Approaches for Avalanche Danger Prediction in the Pacific Northwest

Course project on machine learning methods for predicting avalanche danger levels using weather data from SNOTEL stations and NWAC (Northwest Avalanche Center) forecasts.

## Tech Specifications

**Python**: 3.6+ (f-strings required). Developed and tested on Python 3.9.18
**Dependencies**: 
- pandas
- numpy  
- scikit-learn
- xgboost
- matplotlib
- seaborn
- imbalanced-learn

## How to Run

Ensure you are in the root directory, avalanche-prediction-project/, when running the scripts

### Option 1: Direct Evaluation (Recommended)

Since preprocessed dataset is saved in data/enriched_datasets/, It is possible to directly run the evaluation scripts of the models and obtain results. The script evaluate.py trains 3 models (RF, SVM, XGB), each on a binary and multiclass classification task. Results of best parameters, best cross-validation train recall, testing accuracy, precision, recall, f1, and a classification report are printed out for each model-problem combination. The final print is a summary of models evaluated and their main results (see screenshot). The plot_results.py script plots (in plots/ folder) various graphs and histograms of the results.

```bash
python evaluate.py
python plot_results.py
```

**Screenshots:**

![Evaluation console output start](screenshots/evaluation_output_start.png)
![Evaluation consonle output end](screenshots/evaluation_output_end.png)

![Plot_results.py output](screenshots/plots_console_output.png)

Results saved to:
- `results/model_evaluations_[timestamp].csv` - Performance metrics
- `plots/` - ROC curves, confusion matrices, precision-recall curves, feature importance, per class recall histogram

### Option 2: From Scratch (Full Pipeline), using raw data

The complete workflow from raw data to final results is the following:

```bash
# 1. Data preprocessing
cd preprocessing/
python build_training_datasets.py
python feature_engineering.py

# (Optional) 1.5. Exploratory Data Analysis
python class_imbalance_analysis.py
python correlation_analysis.py
python summary_stats.py

# 2. Run evaluation
cd ..
python evaluate.py
python plot_results.py
```

## Grid Search vs Optimized Mode

By default, `evaluate.py` uses **optimized mode** (already tuned parameters, found through experimentation and previous grid searches).

To simulate full grid search, change line 152 in `evaluate.py`:
```python
# Change from:
features, mode='optimal'

# To:
features, mode='full'
```

**Note**: Full mode takes significantly longer, as is goes through an extensive grid search of parameters.

## Expected Results

- **Best Binary**: RF model with 80% CV score, 69% test accuracy, 75% dangerous recall
- **Best Multiclass**: RF model with 49% macro recall

![Confusion matrices](plots/confusion_matrices.png)
![Precision-recall curves](plots/precision_recall_curves.png)
![ROC-AUC curves](plots/roc_curves_binary.png)

![Per class recall of RF multiclass](plots/rf_multiclass_per_class_recall.png)
![Feature importance of binary RF](plots/feature_importance_rf.png)

![Feature correlation heatmap](plots/feature_correlation_heatmap.png)
![class distributions by elevations](plots/class_distribution_by_elevation.png)