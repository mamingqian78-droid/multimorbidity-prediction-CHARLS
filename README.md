# Machine Learning-Based Early Prediction of Multiple Chronic Disease Risk in Aging Chinese Population

## Overview
This repository contains the complete analytical code for the study:  
**"Machine Learning-Based Early Prediction of Multiple Chronic Disease Risk in Aging Chinese Population: A Retrospective Cohort Study Using CHARLS Data"**

## Data Source
This study used data from the **China Health and Retirement Longitudinal Study (CHARLS)**.  
CHARLS data are publicly available upon application at: http://charls.pku.edu.cn/en  
Raw data files are **not included** in this repository due to data use agreement restrictions.

## Environment
- Python 3.9.7
- All dependencies are listed in `requirements.txt`

To install all required packages:
```bash
pip install -r requirements.txt
```

## File Structure and Execution Order

| File | Description |
|------|-------------|
| `01_data_preprocessing.py` | Missing value imputation (MissForest) and feature engineering |
| `02_feature_selection.py` | LASSO regression and Boruta algorithm for feature selection |
| `03_model_training.py` | SMOTE oversampling, data splitting, model training, and hyperparameter tuning |
| `04_model_evaluation.py` | Performance metrics, Hosmer-Lemeshow test, and bootstrap confidence intervals |
| `05_temporal_validation.py` | Temporal validation using the 2013 CHARLS enrollment cohort |
| `06_feature_importance.py` | Feature importance analysis and Spearman rank correlation |
| `07_shap_analysis.py` | SHAP (Shapley Additive Explanations) analysis for model interpretability |
| `08_dca_analysis.py` | Decision Curve Analysis (DCA) for clinical utility assessment |
| `09_calibration_plot.py` | Calibration curve plotting for all models |

## Usage
1. Place your CHARLS data file in the working directory and update the file path in `01_data_preprocessing.py`.
2. Run scripts sequentially from `01` to `09`.
3. Intermediate outputs (processed datasets, trained models) are saved automatically and loaded by subsequent scripts.

## Output
- Trained model objects saved as `.pkl` files
- Performance tables saved as `.csv` files
- Figures saved as `.png` files (300 dpi, suitable for publication)

## Citation
If you use this code, please cite the corresponding paper.
