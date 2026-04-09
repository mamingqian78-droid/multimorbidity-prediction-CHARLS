"""
02_feature_selection.py
-----------------------
Feature selection using LASSO regression with 10-fold cross-validation
and the Boruta algorithm. The final feature set is the intersection of
variables confirmed by both methods.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Processed Data
# =============================================================================
df = pd.read_csv('data_processed_main_cohort.csv')

OUTCOME = 'incident_multimorbidity'
ALL_PREDICTORS = [c for c in df.columns if c != OUTCOME]

X = df[ALL_PREDICTORS].values
y = df[OUTCOME].values

print(f"Dataset shape: {X.shape}, Outcome prevalence: {y.mean()*100:.1f}%")

# =============================================================================
# 2. Standardise Features
# =============================================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, 'model_scaler.pkl')

# =============================================================================
# 3. LASSO Feature Selection
# =============================================================================
print("\n--- LASSO Feature Selection ---")

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

lasso = LogisticRegressionCV(
    Cs=np.logspace(-4, 4, 100),
    penalty='l1',
    solver='saga',
    cv=cv,
    scoring='roc_auc',
    max_iter=10000,
    random_state=42,
    n_jobs=-1
)
lasso.fit(X_scaled, y)

optimal_C = lasso.C_[0]
optimal_lambda = 1.0 / optimal_C
print(f"Optimal lambda: {optimal_lambda:.4f} (C = {optimal_C:.4f})")

lasso_coefs = pd.Series(np.abs(lasso.coef_[0]), index=ALL_PREDICTORS)
lasso_selected = lasso_coefs[lasso_coefs > 0].index.tolist()

print(f"LASSO selected {len(lasso_selected)} features:")
print(sorted(lasso_selected))

# =============================================================================
# 4. Boruta Feature Selection
# =============================================================================
print("\n--- Boruta Feature Selection ---")

rf_for_boruta = RandomForestClassifier(
    n_estimators=200,
    max_depth=7,
    random_state=42,
    n_jobs=-1
)

boruta_selector = BorutaPy(
    estimator=rf_for_boruta,
    n_estimators='auto',
    max_iter=100,
    random_state=42,
    verbose=1
)
boruta_selector.fit(X_scaled, y)

boruta_selected = [ALL_PREDICTORS[i]
                   for i, confirmed in enumerate(boruta_selector.support_)
                   if confirmed]

print(f"\nBoruta confirmed {len(boruta_selected)} features:")
print(sorted(boruta_selected))

# =============================================================================
# 5. Intersection of Both Methods
# =============================================================================
final_features = sorted(list(set(lasso_selected) & set(boruta_selected)))

print(f"\n--- Final Feature Set (Intersection) ---")
print(f"Number of final features: {len(final_features)}")
print(final_features)

# =============================================================================
# 6. Save Results
# =============================================================================
feature_summary = pd.DataFrame({
    'Feature': ALL_PREDICTORS,
    'LASSO_selected': [f in lasso_selected for f in ALL_PREDICTORS],
    'LASSO_coef_abs': lasso_coefs.values,
    'Boruta_confirmed': boruta_selector.support_,
    'Final_selected': [f in final_features for f in ALL_PREDICTORS]
})
feature_summary.to_csv('output_feature_selection_summary.csv', index=False)

joblib.dump(final_features, 'selected_features.pkl')
joblib.dump(lasso, 'model_lasso.pkl')

print("\nSaved: output_feature_selection_summary.csv")
print("Saved: selected_features.pkl")
print("Saved: model_lasso.pkl")
print("\n[02_feature_selection.py] Completed.")
