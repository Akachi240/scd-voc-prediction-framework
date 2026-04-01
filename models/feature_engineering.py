"""
Feature Engineering for SCD VOC Prediction
============================================
Derives clinically meaningful composite features from raw sensor and lab inputs.
All transformations are grounded in SCD pathophysiology.

Key engineered features:
  - Hypoxia index: composite SpO2 + resp rate signal
  - Sickling stress score: combines temperature, WBC, lactate
  - Dehydration risk: hydration status × heart rate
  - Haematological crisis indicator: Hb drop + reticulocyte surge
  - Chronic burden: prior VOC history × genotype risk
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path


FEATURE_COLS = [
    'age', 'spo2', 'skin_temp', 'heart_rate', 'resp_rate',
    'hb', 'wbc', 'platelets', 'reticulocytes', 'lactate',
    'pain_score', 'hydration', 'recent_infection', 'exertion',
    'prior_voc_12mo', 'hbss_genotype', 'on_hydroxyurea'
]

ENGINEERED_COLS = [
    'hypoxia_index',
    'sickling_stress_score',
    'tachycardia_dehydration',
    'haem_crisis_indicator',
    'chronic_burden_score',
    'febrile_tachycardia',
    'oxygen_delivery_proxy'
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to a DataFrame that already contains FEATURE_COLS.
    Safe to call before or after imputation (handles NaN gracefully).
    Returns a new DataFrame with additional columns.
    """
    df = df.copy()

    # 1. Hypoxia Index: low SpO2 amplified by elevated respiratory rate
    df['hypoxia_index'] = (100 - df['spo2'].fillna(97)) * (df['resp_rate'].fillna(18) / 18)

    # 2. Sickling Stress Score: fever + leukocytosis + elevated lactate
    temp_z   = (df['skin_temp'].fillna(36.8) - 36.8) / 0.8
    wbc_z    = (df['wbc'].fillna(9.0) - 9.0) / 3.5
    lact_z   = (df['lactate'].fillna(1.1) - 1.1) / 0.6
    df['sickling_stress_score'] = temp_z + wbc_z + lact_z

    # 3. Tachycardia-Dehydration: heart rate elevated when dehydrated
    df['tachycardia_dehydration'] = df['heart_rate'].fillna(80) * (1 + (1 - df['hydration'].fillna(0.85)))

    # 4. Haematological Crisis Indicator: Hb fall paired with reticulocyte surge
    hb_inv = 1 / (df['hb'].fillna(8.5) + 0.1)
    retic  = df['reticulocytes'].fillna(4.5) / 10
    df['haem_crisis_indicator'] = hb_inv * (1 + retic)

    # 5. Chronic Burden Score: history of crises × HbSS genotype risk
    genotype_weight = df['hbss_genotype'].fillna(0) * 1.5 + 0.5
    df['chronic_burden_score'] = df['prior_voc_12mo'].fillna(0) * genotype_weight

    # 6. Febrile Tachycardia: temperature elevation × heart rate
    df['febrile_tachycardia'] = (df['skin_temp'].fillna(36.8) - 36.0) * df['heart_rate'].fillna(80) / 100

    # 7. Oxygen Delivery Proxy: Hb × SpO2
    df['oxygen_delivery_proxy'] = df['hb'].fillna(8.5) * df['spo2'].fillna(97) / 100

    return df


def build_preprocessing_pipeline(df_train: pd.DataFrame, save_dir: Path):
    """
    Fit KNN imputer + standard scaler on training data.
    Returns transformed numpy array and saves fitted objects to disk.
    """
    all_cols = FEATURE_COLS + ENGINEERED_COLS

    imputer = KNNImputer(n_neighbors=7, weights='distance')
    X_imputed = imputer.fit_transform(df_train[all_cols])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    joblib.dump(imputer, save_dir / 'imputer.pkl')
    joblib.dump(scaler,  save_dir / 'scaler.pkl')
    print(f"  ✓ Imputer + Scaler fitted and saved to {save_dir}")

    return X_scaled, all_cols


def apply_preprocessing(df: pd.DataFrame, save_dir: Path):
    """
    Apply pre-fitted imputer + scaler to new data (inference time).
    """
    all_cols = FEATURE_COLS + ENGINEERED_COLS
    imputer = joblib.load(save_dir / 'imputer.pkl')
    scaler  = joblib.load(save_dir / 'scaler.pkl')

    X_imputed = imputer.transform(df[all_cols])
    X_scaled  = scaler.transform(X_imputed)
    return X_scaled, all_cols


if __name__ == '__main__':
    sample = pd.DataFrame({
        'age': [25], 'spo2': [89.0], 'skin_temp': [38.9],
        'heart_rate': [115], 'resp_rate': [26], 'hb': [6.8],
        'wbc': [16.2], 'platelets': [210], 'reticulocytes': [9.5],
        'lactate': [3.1], 'pain_score': [8], 'hydration': [0],
        'recent_infection': [1], 'exertion': [1], 'prior_voc_12mo': [3],
        'hbss_genotype': [1], 'on_hydroxyurea': [0]
    })
    out = engineer_features(sample)
    print("Engineered feature preview:")
    for col in ENGINEERED_COLS:
        print(f"  {col}: {out[col].values[0]:.4f}")