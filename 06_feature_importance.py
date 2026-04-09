"""
06_feature_importance.py
------------------------
Feature importance analysis using XGBoost (gain-based) and Random Forest
(Gini impurity-based). Spearman rank correlation between the two rankings.
Domain-level aggregated importance.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Models and Feature Names
# =============================================================================
xgb_model = joblib.load('model_xgboost.pkl')
rf_model  = joblib.load('model_random_forest.pkl')
final_features = joblib.load('selected_features.pkl')

# =============================================================================
# 2. Extract and Normalise Feature Importance Values
# =============================================================================
xgb_imp = xgb_model.feature_importances_
xgb_imp_norm = xgb_imp / xgb_imp.sum()

rf_imp = rf_model.feature_importances_
rf_imp_norm = rf_imp / rf_imp.sum()

importance_df = pd.DataFrame({
    'Feature': final_features,
    'XGBoost_importance': xgb_imp_norm,
    'RF_importance': rf_imp_norm
}).sort_values('XGBoost_importance', ascending=False).reset_index(drop=True)

importance_df['XGBoost_rank'] = importance_df['XGBoost_importance'].rank(ascending=False)
importance_df['RF_rank']      = importance_df['RF_importance'].rank(ascending=False)

print("--- Feature Importance Rankings ---")
print(importance_df[['Feature', 'XGBoost_importance', 'RF_importance']].to_string(index=False))

# =============================================================================
# 3. Spearman Rank Correlation
# =============================================================================
rho, p_val = spearmanr(importance_df['XGBoost_rank'], importance_df['RF_rank'])
print(f"\nSpearman rank correlation (XGBoost vs RF): rho = {rho:.3f}, p = {p_val:.4f}")

# =============================================================================
# 4. Domain-Level Aggregated Importance
# =============================================================================
# Update this mapping to match your final selected features
DOMAIN_MAP = {
    'age': 'Sociodemographic',
    'sex': 'Sociodemographic',
    'marital_status': 'Sociodemographic',
    'education': 'Sociodemographic',
    'residence': 'Sociodemographic',
    'household_income_quintile': 'Socioeconomic',
    'insurance_type': 'Socioeconomic',
    'insurance_coverage': 'Socioeconomic',
    'employment_status': 'Socioeconomic',
    'smoking_status': 'Lifestyle',
    'alcohol_consumption': 'Lifestyle',
    'physical_activity': 'Lifestyle',
    'bmi': 'Health Status',
    'self_rated_health': 'Health Status',
    'adl_limitation': 'Health Status',
    'depressive_symptoms': 'Health Status',
    'baseline_disease_count': 'Baseline Disease'
}

importance_df['Domain'] = importance_df['Feature'].map(DOMAIN_MAP).fillna('Other')
domain_imp = (importance_df.groupby('Domain')['XGBoost_importance']
              .sum().sort_values(ascending=False) * 100)

print("\n--- Domain-Level Aggregated Importance ---")
for domain, pct in domain_imp.items():
    print(f"  {domain}: {pct:.1f}%")

# =============================================================================
# 5. Plot Feature Importance
# =============================================================================
top_n = min(15, len(importance_df))
plot_df = importance_df.head(top_n).sort_values('XGBoost_importance')

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(plot_df['Feature'], plot_df['XGBoost_importance'],
        color='steelblue', edgecolor='white', height=0.7)
ax.set_xlabel('Normalised Feature Importance (Gain)', fontsize=11)
ax.set_title('XGBoost Feature Importance', fontsize=12, fontweight='bold')
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.savefig('figure_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nSaved: figure_feature_importance.png")

# =============================================================================
# 6. Save Results
# =============================================================================
importance_df.to_csv('output_feature_importance.csv', index=False)
domain_imp.reset_index().rename(
    columns={'XGBoost_importance': 'Importance_pct'}
).to_csv('output_domain_importance.csv', index=False)

print("Saved: output_feature_importance.csv")
print("Saved: output_domain_importance.csv")
print("\n[06_feature_importance.py] Completed.")
