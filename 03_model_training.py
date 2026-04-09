"""
03_model_training.py
--------------------
Stratified train/test split (70/30), SMOTE oversampling on the training set,
and training of five machine learning models with grid search hyperparameter
optimisation using 10-fold cross-validated AUROC as the selection criterion.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Data and Selected Features
# =============================================================================
df = pd.read_csv('data_processed_main_cohort.csv')
final_features = joblib.load('selected_features.pkl')
scaler = joblib.load('model_scaler.pkl')

OUTCOME = 'incident_multimorbidity'

X = df[final_features].values
y = df[OUTCOME].values

print(f"Feature set ({len(final_features)} features): {final_features}")
print(f"Dataset shape: {X.shape}")

# =============================================================================
# 2. Stratified Train / Test Split (70% / 30%)
# =============================================================================
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42
)

print(f"\nTraining set: {X_train_raw.shape[0]} samples "
      f"(outcome prevalence: {y_train.mean()*100:.1f}%)")
print(f"Testing set:  {X_test_raw.shape[0]} samples "
      f"(outcome prevalence: {y_test.mean()*100:.1f}%)")

X_train = scaler.transform(X_train_raw)
X_test = scaler.transform(X_test_raw)

# =============================================================================
# 3. SMOTE Oversampling (applied to training set only)
# =============================================================================
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE — Training set: {X_train_sm.shape[0]} samples "
      f"(outcome prevalence: {y_train_sm.mean()*100:.1f}%)")

# =============================================================================
# 4. Define Hyperparameter Search Spaces
# =============================================================================
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

param_grids = {
    'Logistic Regression': {
        'model': LogisticRegression(
            penalty='l2', solver='lbfgs', max_iter=5000, random_state=42
        ),
        'params': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100]
        }
    },
    'Random Forest': {
        'model': RandomForestClassifier(random_state=42, n_jobs=-1),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 7, 10, None],
            'min_samples_leaf': [1, 2, 5]
        }
    },
    'XGBoost': {
        'model': XGBClassifier(
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1
        ),
        'params': {
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'n_estimators': [100, 200, 300],
            'subsample': [0.7, 0.8, 1.0],
            'colsample_bytree': [0.7, 0.8, 1.0]
        }
    },
    'SVM': {
        'model': SVC(kernel='rbf', probability=True, random_state=42),
        'params': {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
        }
    },
    'k-Nearest Neighbors': {
        'model': KNeighborsClassifier(n_jobs=-1),
        'params': {
            'n_neighbors': [3, 5, 7, 9, 11, 15, 21]
        }
    }
}

# =============================================================================
# 5. Train All Models with Grid Search
# =============================================================================
trained_models = {}
best_params_log = {}

for name, config in param_grids.items():
    print(f"\n--- Training: {name} ---")
    grid_search = GridSearchCV(
        estimator=config['model'],
        param_grid=config['params'],
        scoring='roc_auc',
        cv=cv,
        n_jobs=-1,
        verbose=0,
        refit=True
    )
    grid_search.fit(X_train_sm, y_train_sm)

    best_params_log[name] = grid_search.best_params_
    trained_models[name] = grid_search.best_estimator_

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV AUROC:   {grid_search.best_score_:.4f}")

# =============================================================================
# 6. Save Results
# =============================================================================
for name, model in trained_models.items():
    safe_name = name.lower().replace(' ', '_').replace('-', '_')
    joblib.dump(model, f'model_{safe_name}.pkl')
    print(f"Saved: model_{safe_name}.pkl")

params_df = pd.DataFrame(best_params_log).T
params_df.to_csv('output_hyperparameters.csv')
print("\nSaved: output_hyperparameters.csv")

np.save('X_train.npy', X_train_sm)
np.save('y_train.npy', y_train_sm)
np.save('X_test.npy', X_test)
np.save('y_test.npy', y_test)

print("Saved: X_train.npy, y_train.npy, X_test.npy, y_test.npy")
print("\n[03_model_training.py] Completed.")
