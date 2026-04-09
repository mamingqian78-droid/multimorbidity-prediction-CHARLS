"""
07_shap_analysis.py
-------------------
SHAP (Shapley Additive Explanations) analysis for the XGBoost model.
Produces beeswarm summary plot, bar plot, dependence plots for top predictors,
and a waterfall plot for a representative individual prediction.
"""

import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Model and Data
# =============================================================================
xgb_model      = joblib.load('model_xgboost.pkl')
final_features = joblib.load('selected_features.pkl')

X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

X_test_df = pd.DataFrame(X_test, columns=final_features)

print(f"Computing SHAP values for {X_test.shape[0]} test samples...")

# =============================================================================
# 2. Compute SHAP Values
# =============================================================================
explainer  = shap.TreeExplainer(xgb_model)
shap_values = explainer(X_test_df)

# Use positive-class SHAP values for binary classification
shap_pos = shap_values[..., 1] if shap_values.values.ndim == 3 else shap_values

print("SHAP values computed.")
mean_abs_shap = pd.Series(
    np.abs(shap_pos.values).mean(axis=0),
    index=final_features
).sort_values(ascending=False)

print("\nMean |SHAP| per feature (top 10):")
print(mean_abs_shap.head(10).to_string())

# =============================================================================
# 3. Beeswarm Summary Plot
# =============================================================================
fig, ax = plt.subplots(figsize=(9, 7))
shap.plots.beeswarm(shap_pos, max_display=15, show=False)
plt.title('SHAP Summary Plot — XGBoost',
          fontsize=13, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('figure_shap_beeswarm.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nSaved: figure_shap_beeswarm.png")

# =============================================================================
# 4. Bar Plot (Mean Absolute SHAP)
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 6))
shap.plots.bar(shap_pos, max_display=15, show=False)
plt.title('Mean |SHAP| Feature Importance — XGBoost',
          fontsize=12, fontweight='bold', pad=10)
plt.tight_layout()
plt.savefig('figure_shap_bar.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_shap_bar.png")

# =============================================================================
# 5. Dependence Plots for Top 4 Features
# =============================================================================
top_features = mean_abs_shap.head(4).index.tolist()

fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()

for i, feature in enumerate(top_features):
    shap.dependence_plot(
        feature,
        shap_pos.values,
        X_test_df,
        ax=axes[i],
        show=False
    )
    axes[i].set_title(f'SHAP Dependence: {feature}', fontsize=10)
    axes[i].spines[['top', 'right']].set_visible(False)

plt.suptitle('SHAP Dependence Plots — Top 4 Predictors',
             fontsize=12, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('figure_shap_dependence.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_shap_dependence.png")

# =============================================================================
# 6. Waterfall Plot for a Representative Individual
# =============================================================================
# Select the sample with predicted probability closest to the population mean
xgb_probs = xgb_model.predict_proba(X_test)[:, 1]
rep_idx   = int(np.argmin(np.abs(xgb_probs - xgb_probs.mean())))

fig, ax = plt.subplots(figsize=(9, 6))
shap.plots.waterfall(shap_pos[rep_idx], max_display=15, show=False)
plt.title('SHAP Waterfall Plot — Representative Individual',
          fontsize=11, fontweight='bold', pad=10)
plt.tight_layout()
plt.savefig('figure_shap_waterfall.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_shap_waterfall.png")

# =============================================================================
# 7. Save SHAP Values
# =============================================================================
pd.DataFrame(shap_pos.values, columns=final_features).to_csv(
    'output_shap_values.csv', index=False)
mean_abs_shap.reset_index().rename(
    columns={'index': 'Feature', 0: 'Mean_abs_SHAP'}
).to_csv('output_shap_mean_importance.csv', index=False)

print("Saved: output_shap_values.csv")
print("Saved: output_shap_mean_importance.csv")
print("\n[07_shap_analysis.py] Completed.")
