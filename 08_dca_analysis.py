"""
08_dca_analysis.py
------------------
Decision Curve Analysis (DCA) for all five machine learning models.
Evaluates net clinical benefit across a range of probability thresholds,
comparing each model against the treat-all and treat-none reference strategies.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Data and Models
# =============================================================================
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

MODEL_NAMES = [
    'Logistic Regression', 'Random Forest',
    'XGBoost', 'SVM', 'k-Nearest Neighbors'
]
MODEL_FILES = [
    'model_logistic_regression.pkl', 'model_random_forest.pkl',
    'model_xgboost.pkl', 'model_svm.pkl', 'model_k_nearest_neighbors.pkl'
]
models = {name: joblib.load(f) for name, f in zip(MODEL_NAMES, MODEL_FILES)}

prevalence = y_test.mean()
print(f"Test set: n={len(y_test)}, prevalence={prevalence:.3f}")

# =============================================================================
# 2. DCA Computation Functions
# =============================================================================
def compute_net_benefit(y_true, y_prob, thresholds):
    """
    Net Benefit = TP/n - FP/n * (pt / (1 - pt))
    where pt is the decision probability threshold.
    """
    net_benefits = []
    n = len(y_true)
    for pt in thresholds:
        y_pred = (y_prob >= pt).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        nb = (tp / n) - (fp / n) * (pt / (1 - pt))
        net_benefits.append(nb)
    return np.array(net_benefits)


def compute_treat_all(y_true, thresholds):
    """Net benefit of the treat-all reference strategy."""
    prev = y_true.mean()
    return np.array([
        prev - (1 - prev) * (pt / (1 - pt)) for pt in thresholds
    ])


# =============================================================================
# 3. Compute DCA for All Models
# =============================================================================
thresholds = np.linspace(0.01, 0.99, 200)

dca_results  = {}
for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]
    dca_results[name] = compute_net_benefit(y_test, y_prob, thresholds)

treat_all_nb  = compute_treat_all(y_test, thresholds)
treat_none_nb = np.zeros(len(thresholds))

# =============================================================================
# 4. Plot DCA — All Models
# =============================================================================
COLORS = {
    'XGBoost': '#1f77b4',
    'Random Forest': '#ff7f0e',
    'Logistic Regression': '#2ca02c',
    'SVM': '#d62728',
    'k-Nearest Neighbors': '#9467bd'
}
LINESTYLES = {
    'XGBoost': '-',
    'Random Forest': '--',
    'Logistic Regression': '-.',
    'SVM': ':',
    'k-Nearest Neighbors': (0, (3, 1, 1, 1))
}

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(thresholds, treat_all_nb,  color='gray',  linewidth=1.5,
        linestyle='--', label='Treat All')
ax.plot(thresholds, treat_none_nb, color='black', linewidth=1.5,
        linestyle=':', label='Treat None')

for name in MODEL_NAMES:
    nb = np.where(dca_results[name] < -0.05, np.nan, dca_results[name])
    ax.plot(thresholds, nb,
            color=COLORS[name], linestyle=LINESTYLES[name],
            linewidth=2, label=name)

ax.set_xlabel('Threshold Probability', fontsize=12)
ax.set_ylabel('Net Benefit', fontsize=12)
ax.set_title('Decision Curve Analysis', fontsize=13, fontweight='bold')
ax.set_xlim(0, 0.8)
ax.set_ylim(-0.05, prevalence + 0.05)
ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
ax.spines[['top', 'right']].set_visible(False)
ax.axhline(0, color='black', linewidth=0.8, alpha=0.5)

plt.tight_layout()
plt.savefig('figure_dca_all_models.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_dca_all_models.png")

# =============================================================================
# 5. Plot DCA — XGBoost Only
# =============================================================================
fig, ax = plt.subplots(figsize=(8, 5.5))

ax.plot(thresholds, treat_all_nb,  color='gray',  linewidth=1.5,
        linestyle='--', label='Treat All')
ax.plot(thresholds, treat_none_nb, color='black', linewidth=1.5,
        linestyle=':', label='Treat None')

nb_xgb = np.where(dca_results['XGBoost'] < -0.05, np.nan,
                  dca_results['XGBoost'])
ax.plot(thresholds, nb_xgb,
        color='#1f77b4', linewidth=2.5, label='XGBoost')

ax.set_xlabel('Threshold Probability', fontsize=12)
ax.set_ylabel('Net Benefit', fontsize=12)
ax.set_title('Decision Curve Analysis — XGBoost',
             fontsize=12, fontweight='bold')
ax.set_xlim(0, 0.8)
ax.set_ylim(-0.05, prevalence + 0.05)
ax.legend(loc='upper right', fontsize=10)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('figure_dca_xgboost.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_dca_xgboost.png")

# =============================================================================
# 6. Save DCA Data
# =============================================================================
dca_df = pd.DataFrame({'Threshold': thresholds,
                        'Treat_All': treat_all_nb,
                        'Treat_None': treat_none_nb})
for name in MODEL_NAMES:
    dca_df[f"NB_{name.replace(' ', '_')}"] = dca_results[name]

dca_df.to_csv('output_dca_results.csv', index=False)
print("Saved: output_dca_results.csv")
print("\n[08_dca_analysis.py] Completed.")
