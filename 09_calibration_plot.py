"""
09_calibration_plot.py
----------------------
Calibration curve plotting for all five machine learning models on both
the internal testing set and the temporal validation set.
Observed event rates are plotted against mean predicted probabilities
across risk deciles. Hosmer-Lemeshow test results are annotated.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
from scipy import stats
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Data and Models
# =============================================================================
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')
X_val  = np.load('X_val.npy')
y_val  = np.load('y_val.npy')

MODEL_NAMES = [
    'Logistic Regression', 'Random Forest',
    'XGBoost', 'SVM', 'k-Nearest Neighbors'
]
MODEL_FILES = [
    'model_logistic_regression.pkl', 'model_random_forest.pkl',
    'model_xgboost.pkl', 'model_svm.pkl', 'model_k_nearest_neighbors.pkl'
]
models = {name: joblib.load(f) for name, f in zip(MODEL_NAMES, MODEL_FILES)}

COLORS = {
    'XGBoost': '#1f77b4',
    'Random Forest': '#ff7f0e',
    'Logistic Regression': '#2ca02c',
    'SVM': '#d62728',
    'k-Nearest Neighbors': '#9467bd'
}

# =============================================================================
# 2. Hosmer-Lemeshow Test
# =============================================================================
def hosmer_lemeshow_test(y_true, y_prob, g=10):
    df_hl = pd.DataFrame({'prob': y_prob, 'outcome': y_true})
    df_hl['decile'] = pd.qcut(df_hl['prob'], q=g,
                               duplicates='drop', labels=False)
    grouped = df_hl.groupby('decile').agg(
        observed=('outcome', 'sum'),
        expected=('prob', 'sum'),
        n=('outcome', 'count')
    ).reset_index()
    chi2 = (
        ((grouped['observed'] - grouped['expected']) ** 2 /
         (grouped['expected'] * (1 - grouped['expected'] / grouped['n'])))
        .sum()
    )
    p_value = 1 - stats.chi2.cdf(chi2, df=g - 2)
    return chi2, p_value

# =============================================================================
# 3. Calibration Plots — All Models
# =============================================================================
def plot_calibration_all(X, y, models, dataset_label, filename):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()

    # Combined panel
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1.5,
                 label='Perfect calibration')
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel('Mean Predicted Probability', fontsize=10)
    axes[0].set_ylabel('Observed Event Rate', fontsize=10)
    axes[0].set_title(f'All Models — {dataset_label}',
                      fontsize=10, fontweight='bold')
    axes[0].spines[['top', 'right']].set_visible(False)

    hl_results = {}

    for i, name in enumerate(MODEL_NAMES):
        y_prob = models[name].predict_proba(X)[:, 1]
        prob_true, prob_pred = calibration_curve(y, y_prob,
                                                  n_bins=10,
                                                  strategy='quantile')
        chi2, p_hl = hosmer_lemeshow_test(y, y_prob)
        hl_results[name] = (chi2, p_hl)

        axes[0].plot(prob_pred, prob_true,
                     color=COLORS[name], linewidth=1.5,
                     marker='o', markersize=4, label=name)

        ax = axes[i + 1]
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, alpha=0.7)
        ax.plot(prob_pred, prob_true,
                color=COLORS[name], linewidth=2,
                marker='o', markersize=5)
        ax.fill_between(prob_pred, prob_true, prob_pred,
                        alpha=0.08, color=COLORS[name])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Mean Predicted Probability', fontsize=9)
        ax.set_ylabel('Observed Event Rate', fontsize=9)
        ax.set_title(f'{name}\nHL: χ²={chi2:.2f}, p={p_hl:.3f}',
                     fontsize=9, fontweight='bold')
        ax.spines[['top', 'right']].set_visible(False)

    axes[0].legend(loc='upper left', fontsize=7, framealpha=0.9)
    plt.suptitle(f'Calibration Curves — {dataset_label}',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filename}")
    return hl_results


print("\n--- Calibration: Testing Set ---")
hl_test = plot_calibration_all(
    X_test, y_test, models,
    dataset_label='Internal Testing Set',
    filename='figure_calibration_testing.png'
)
for name, (chi2, p) in hl_test.items():
    print(f"  {name}: chi2={chi2:.2f}, p={p:.3f}")

print("\n--- Calibration: Temporal Validation Set ---")
hl_val = plot_calibration_all(
    X_val, y_val, models,
    dataset_label='Temporal Validation Set',
    filename='figure_calibration_temporal_validation.png'
)
for name, (chi2, p) in hl_val.items():
    print(f"  {name}: chi2={chi2:.2f}, p={p:.3f}")

# =============================================================================
# 4. Publication-Quality XGBoost Calibration (Single Figure)
# =============================================================================
xgb_model = models['XGBoost']

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, (X_data, y_data, label) in zip(
    axes,
    [(X_test, y_test, 'Internal Testing Set'),
     (X_val,  y_val,  'Temporal Validation Set')]
):
    y_prob = xgb_model.predict_proba(X_data)[:, 1]
    prob_true, prob_pred = calibration_curve(y_data, y_prob,
                                              n_bins=10,
                                              strategy='quantile')
    chi2, p_hl = hosmer_lemeshow_test(y_data, y_prob)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5,
            label='Perfect calibration', alpha=0.8)
    ax.plot(prob_pred, prob_true,
            color='#1f77b4', linewidth=2.5,
            marker='o', markersize=6, label='XGBoost')
    ax.fill_between(prob_pred, prob_true, prob_pred,
                    alpha=0.1, color='#1f77b4')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax.set_ylabel('Observed Event Rate', fontsize=11)
    ax.set_title(f'XGBoost — {label}\nHL: χ²={chi2:.2f}, p={p_hl:.3f}',
                 fontsize=10, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)

plt.suptitle('XGBoost Calibration Curves',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('figure_calibration_xgboost.png', dpi=300, bbox_inches='tight')
plt.close()
print("Saved: figure_calibration_xgboost.png")

# =============================================================================
# 5. Save Hosmer-Lemeshow Summary
# =============================================================================
hl_summary = []
for name in MODEL_NAMES:
    chi2_t, p_t = hl_test[name]
    chi2_v, p_v = hl_val[name]
    hl_summary.append({
        'Model': name,
        'HL_chi2_testing': round(chi2_t, 2),
        'HL_p_testing': round(p_t, 3),
        'HL_chi2_validation': round(chi2_v, 2),
        'HL_p_validation': round(p_v, 3)
    })

pd.DataFrame(hl_summary).to_csv('output_hosmer_lemeshow.csv', index=False)
print("Saved: output_hosmer_lemeshow.csv")
print("\n[09_calibration_plot.py] Completed.")
