"""
05_temporal_validation.py
-------------------------
Temporal validation of all five trained models using the independent
2013 CHARLS enrollment cohort. Applies the same preprocessing pipeline
(imputation and scaling) fitted on the main cohort.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, confusion_matrix, roc_curve)
from scipy import stats
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Temporal Validation Data
# =============================================================================
# Update the file path to your 2013 CHARLS enrollment cohort data
df_val = pd.read_csv('your_charls_2013_validation_data_path.csv')

final_features = joblib.load('selected_features.pkl')
scaler = joblib.load('model_scaler.pkl')
imputer = joblib.load('model_missforest_imputer.pkl')

OUTCOME = 'incident_multimorbidity'

X_val_raw = df_val[final_features].values
y_val = df_val[OUTCOME].values

X_val_imputed = imputer.transform(X_val_raw)
X_val = scaler.transform(X_val_imputed)

print(f"Temporal validation set: {X_val.shape[0]} samples "
      f"(outcome prevalence: {y_val.mean()*100:.1f}%)")

# =============================================================================
# 2. Load Trained Models
# =============================================================================
MODEL_NAMES = [
    'Logistic Regression', 'Random Forest',
    'XGBoost', 'SVM', 'k-Nearest Neighbors'
]
MODEL_FILES = [
    'model_logistic_regression.pkl', 'model_random_forest.pkl',
    'model_xgboost.pkl', 'model_svm.pkl', 'model_k_nearest_neighbors.pkl'
]
models = {name: joblib.load(f) for name, f in zip(MODEL_NAMES, MODEL_FILES)}

# =============================================================================
# 3. Helper Functions
# =============================================================================
def get_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    return {
        'AUROC': roc_auc_score(y_true, y_prob),
        'AUPRC': average_precision_score(y_true, y_prob),
        'Accuracy': accuracy_score(y_true, y_pred),
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'PPV': ppv,
        'NPV': npv
    }


def youden_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return thresholds[np.argmax(tpr - fpr)]


def bootstrap_ci(y_true, y_prob, metric_fn, n_boot=1000, ci=0.95, seed=42):
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_prob[idx]))
    alpha = (1 - ci) / 2
    return np.percentile(scores, [alpha * 100, (1 - alpha) * 100])


def hosmer_lemeshow_test(y_true, y_prob, g=10):
    df_hl = pd.DataFrame({'prob': y_prob, 'outcome': y_true})
    df_hl['decile'] = pd.qcut(df_hl['prob'], q=g, duplicates='drop', labels=False)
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
# 4. Evaluate All Models on Temporal Validation Set
# =============================================================================
results = []

for name, model in models.items():
    y_prob = model.predict_proba(X_val)[:, 1]
    threshold = youden_threshold(y_val, y_prob)
    metrics = get_metrics(y_val, y_prob, threshold=threshold)

    auroc_ci = bootstrap_ci(y_val, y_prob,
                             lambda yt, yp: roc_auc_score(yt, yp))
    auprc_ci = bootstrap_ci(y_val, y_prob,
                             lambda yt, yp: average_precision_score(yt, yp))
    chi2, p_hl = hosmer_lemeshow_test(y_val, y_prob)

    results.append({
        'Model': name,
        'Dataset': 'Temporal Validation',
        'AUROC': f"{metrics['AUROC']:.3f} ({auroc_ci[0]:.3f}-{auroc_ci[1]:.3f})",
        'AUPRC': f"{metrics['AUPRC']:.3f} ({auprc_ci[0]:.3f}-{auprc_ci[1]:.3f})",
        'Accuracy': round(metrics['Accuracy'], 3),
        'Sensitivity': round(metrics['Sensitivity'], 3),
        'Specificity': round(metrics['Specificity'], 3),
        'PPV': round(metrics['PPV'], 3),
        'NPV': round(metrics['NPV'], 3),
        'HL_chi2': round(chi2, 2),
        'HL_p': round(p_hl, 3)
    })

    print(f"\n{name} — Temporal Validation")
    print(f"  AUROC: {metrics['AUROC']:.3f} "
          f"(95% CI: {auroc_ci[0]:.3f}-{auroc_ci[1]:.3f})")
    print(f"  AUPRC: {metrics['AUPRC']:.3f} "
          f"(95% CI: {auprc_ci[0]:.3f}-{auprc_ci[1]:.3f})")
    print(f"  Accuracy: {metrics['Accuracy']:.3f}  "
          f"Sensitivity: {metrics['Sensitivity']:.3f}  "
          f"Specificity: {metrics['Specificity']:.3f}")
    print(f"  PPV: {metrics['PPV']:.3f}  NPV: {metrics['NPV']:.3f}")
    print(f"  Hosmer-Lemeshow: chi2={chi2:.2f}, p={p_hl:.3f}")

# Save arrays for downstream scripts
xgb_model = models['XGBoost']
np.save('y_prob_xgb_val.npy', xgb_model.predict_proba(X_val)[:, 1])
np.save('y_val.npy', y_val)
np.save('X_val.npy', X_val)

# =============================================================================
# 5. Save Results
# =============================================================================
pd.DataFrame(results).to_csv(
    'output_model_performance_temporal_validation.csv', index=False)

print("\nSaved: output_model_performance_temporal_validation.csv")
print("Saved: y_prob_xgb_val.npy, y_val.npy, X_val.npy")
print("\n[05_temporal_validation.py] Completed.")
