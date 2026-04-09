"""
01_data_preprocessing.py
------------------------
Missing value imputation using the MissForest algorithm and feature engineering.
Outputs the processed dataset and fitted imputer for use in downstream scripts.
"""

import numpy as np
import pandas as pd
from missingpy import MissForest
import joblib
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. Load Data
# =============================================================================
# Update the file path to point to your CHARLS data file
df = pd.read_csv('your_charls_data_path.csv')

print(f"Raw dataset shape: {df.shape}")

# =============================================================================
# 2. Define Variables
# =============================================================================
# 14 chronic conditions used to define the multimorbidity outcome
CHRONIC_CONDITIONS = [
    'hypertension', 'diabetes', 'cancer', 'chronic_lung_disease',
    'heart_disease', 'stroke', 'kidney_disease', 'liver_disease',
    'digestive_disease', 'psychiatric_disorder', 'memory_disease',
    'arthritis', 'asthma', 'dyslipidemia'
]

# 28 candidate predictor variables across 5 domains
SOCIODEMOGRAPHIC = ['age', 'sex', 'marital_status', 'education', 'residence']

SOCIOECONOMIC = ['household_income_quintile', 'insurance_type',
                 'insurance_coverage', 'employment_status']

LIFESTYLE = ['smoking_status', 'alcohol_consumption', 'physical_activity']

HEALTH_STATUS = ['bmi', 'self_rated_health', 'adl_limitation',
                 'depressive_symptoms']

BASELINE_DISEASE = ['baseline_disease_count']

ALL_PREDICTORS = (SOCIODEMOGRAPHIC + SOCIOECONOMIC +
                  LIFESTYLE + HEALTH_STATUS + BASELINE_DISEASE)

OUTCOME = 'incident_multimorbidity'

# =============================================================================
# 3. Define Outcome Variable
# =============================================================================
df['baseline_disease_count'] = df[CHRONIC_CONDITIONS].sum(axis=1)
df['followup_disease_count'] = df[[f'{c}_followup' for c in CHRONIC_CONDITIONS]].sum(axis=1)

# Exclude participants with multimorbidity at baseline
df = df[df['baseline_disease_count'] < 2].copy()
print(f"After excluding baseline multimorbidity: {df.shape}")

# Incident multimorbidity: accumulation of >= 2 chronic conditions at follow-up
df[OUTCOME] = (df['followup_disease_count'] >= 2).astype(int)
print(f"Incident multimorbidity: "
      f"{df[OUTCOME].sum()} / {len(df)} "
      f"({df[OUTCOME].mean()*100:.1f}%)")

# =============================================================================
# 4. Apply Inclusion and Exclusion Criteria
# =============================================================================
# Restrict to participants aged >= 45 at baseline
df = df[df['age'] >= 45].copy()

# Remove participants with excessive missing predictor information
missing_threshold = 0.50
row_missing = df[ALL_PREDICTORS].isnull().mean(axis=1)
df = df[row_missing < missing_threshold].copy()
print(f"After exclusion criteria: {df.shape}")

# =============================================================================
# 5. Report Missing Data Per Variable
# =============================================================================
print("\n--- Missing Data Summary ---")
missing_summary = pd.DataFrame({
    'Variable': ALL_PREDICTORS,
    'Missing_n': [df[v].isnull().sum() for v in ALL_PREDICTORS],
    'Missing_pct': [df[v].isnull().mean() * 100 for v in ALL_PREDICTORS]
}).sort_values('Missing_pct', ascending=False)

print(missing_summary.to_string(index=False))
missing_summary.to_csv('output_missing_data_summary.csv', index=False)
print("\nSaved: output_missing_data_summary.csv")

# =============================================================================
# 6. MissForest Imputation
# =============================================================================
categorical_vars = (SOCIODEMOGRAPHIC[1:] +
                    SOCIOECONOMIC +
                    LIFESTYLE +
                    ['adl_limitation', 'depressive_symptoms'])

df_impute = df[ALL_PREDICTORS].copy()
cat_cols_idx = [ALL_PREDICTORS.index(v) for v in categorical_vars
                if v in ALL_PREDICTORS]

imputer = MissForest(max_iter=10, n_estimators=100, random_state=42)
df_imputed_array = imputer.fit_transform(df_impute.values,
                                          cat_vars=cat_cols_idx)

df_imputed = pd.DataFrame(df_imputed_array,
                           columns=ALL_PREDICTORS,
                           index=df.index)

print(f"\nMissForest OOB error (continuous): {imputer.gamma_msm:.3f}")
print(f"MissForest OOB error (categorical): {imputer.gamma_pfc:.3f}")

# =============================================================================
# 7. Save Processed Data
# =============================================================================
df_final = df_imputed.copy()
df_final[OUTCOME] = df[OUTCOME].values

print(f"\nFinal dataset shape: {df_final.shape}")

df_final.to_csv('data_processed_main_cohort.csv', index=False)
joblib.dump(imputer, 'model_missforest_imputer.pkl')

print("Saved: data_processed_main_cohort.csv")
print("Saved: model_missforest_imputer.pkl")
print("\n[01_data_preprocessing.py] Completed.")
