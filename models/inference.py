"""
SCD VOC Inference Engine
=========================
Takes a patient's current sensor readings and clinical data,
runs the trained model, and returns:
  - Predicted class (Stable / VOC / Mimic)
  - Confidence scores per class
  - Clinical risk level (LOW / MODERATE / HIGH / CRITICAL)
  - Alert message formatted for SMS/USSD delivery
  - Explanation of the top contributing factors

SMS alert format is kept to <160 characters for single SMS delivery
to avoid cost issues on Nigerian mobile networks.
"""

import sys
import json
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings('ignore')

ROOT      = Path(__file__).parent.parent
MODEL_DIR = ROOT / 'models'
sys.path.insert(0, str(MODEL_DIR))

from feature_engineering import engineer_features, FEATURE_COLS, ENGINEERED_COLS

CLASS_NAMES  = {0: 'Stable', 1: 'VOC', 2: 'Mimic'}
RISK_LEVELS  = {
    'Stable': 'LOW',
    'VOC':    'CRITICAL',
    'Mimic':  'MODERATE'
}

VOC_ALERT_THRESHOLD   = 0.45
MIMIC_ALERT_THRESHOLD = 0.50


def load_model():
    model_path = MODEL_DIR / 'scd_voc_stacking_model.pkl'
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run models/train.py first."
        )
    return joblib.load(model_path)


def load_preprocessors():
    imputer = joblib.load(MODEL_DIR / 'imputer.pkl')
    scaler  = joblib.load(MODEL_DIR / 'scaler.pkl')
    return imputer, scaler


def validate_input(patient_data: dict) -> dict:
    required = ['patient_id']
    for r in required:
        if r not in patient_data:
            raise ValueError(f"Missing required field: {r}")
    for col in FEATURE_COLS:
        if col not in patient_data:
            patient_data[col] = None
    return patient_data


def get_risk_explanation(features_df: pd.DataFrame, y_prob: np.ndarray) -> list:
    row = features_df.iloc[0]
    factors = []

    spo2 = row.get('spo2')
    if spo2 is not None and not np.isnan(spo2):
        if spo2 < 90:
            factors.append(('SpO2', 'CRITICAL', f'Oxygen saturation critically low at {spo2:.1f}%'))
        elif spo2 < 94:
            factors.append(('SpO2', 'HIGH', f'Oxygen saturation reduced at {spo2:.1f}%'))

    temp = row.get('skin_temp')
    if temp is not None and not np.isnan(temp):
        if temp >= 38.5:
            factors.append(('Temperature', 'HIGH', f'Fever detected: {temp:.1f}°C'))

    hr = row.get('heart_rate')
    if hr is not None and not np.isnan(hr):
        if hr >= 110:
            factors.append(('Heart Rate', 'HIGH', f'Tachycardia: {hr:.0f} bpm'))

    pain = row.get('pain_score')
    if pain is not None and not np.isnan(pain):
        if pain >= 7:
            factors.append(('Pain Score', 'CRITICAL', f'Severe pain: {pain:.0f}/10'))
        elif pain >= 4:
            factors.append(('Pain Score', 'MODERATE', f'Moderate pain: {pain:.0f}/10'))

    wbc = row.get('wbc')
    if wbc is not None and not np.isnan(wbc):
        if wbc >= 15:
            factors.append(('WBC', 'HIGH', f'Leukocytosis: {wbc:.1f} ×10³/µL'))

    hb = row.get('hb')
    if hb is not None and not np.isnan(hb):
        if hb < 7:
            factors.append(('Haemoglobin', 'HIGH', f'Anaemia: Hb {hb:.1f} g/dL'))

    hydration = row.get('hydration')
    if hydration == 0:
        factors.append(('Hydration', 'MODERATE', 'Patient assessed as dehydrated'))

    hypoxia_idx = row.get('hypoxia_index')
    if hypoxia_idx is not None and not np.isnan(hypoxia_idx):
        if hypoxia_idx > 15:
            factors.append(('Hypoxia Index', 'HIGH', f'Composite hypoxia score elevated: {hypoxia_idx:.1f}'))

    stress = row.get('sickling_stress_score')
    if stress is not None and not np.isnan(stress):
        if stress > 2.0:
            factors.append(('Sickling Stress', 'HIGH', f'Composite sickling stress elevated: {stress:.2f}'))

    severity_order = {'CRITICAL': 0, 'HIGH': 1, 'MODERATE': 2, 'LOW': 3}
    factors.sort(key=lambda x: severity_order.get(x[1], 4))
    return factors[:5]


def format_sms_alert(patient_id: str, predicted_class: str,
                     voc_prob: float, risk_factors: list, timestamp: str) -> str:
    risk = RISK_LEVELS[predicted_class]
    top_factor = risk_factors[0][2] if risk_factors else 'Review patient'

    if predicted_class == 'VOC':
        msg = (f"[SCD-ALERT] {patient_id} | RISK:{risk} | VOC:{voc_prob*100:.0f}% "
               f"| {top_factor[:60]} | {timestamp}")
    elif predicted_class == 'Mimic':
        msg = (f"[SCD-ALERT] {patient_id} | RISK:{risk} | Possible mimic. "
               f"Rule out malaria/typhoid. {top_factor[:45]} | {timestamp}")
    else:
        msg = (f"[SCD-ALERT] {patient_id} | RISK:LOW | Stable. Routine monitoring. "
               f"VOC prob:{voc_prob*100:.0f}% | {timestamp}")

    return msg[:160]


def predict(patient_data: dict, model=None, imputer=None, scaler=None) -> dict:
    if model is None:
        model = load_model()
    if imputer is None or scaler is None:
        imputer, scaler = load_preprocessors()

    patient_data = validate_input(patient_data)
    patient_id   = patient_data.pop('patient_id')
    timestamp    = datetime.now().strftime('%d/%m/%Y %H:%M')

    df = pd.DataFrame([patient_data])
    df = engineer_features(df)
    all_cols = FEATURE_COLS + ENGINEERED_COLS

    X_imputed = imputer.transform(df[all_cols])
    X_scaled  = scaler.transform(X_imputed)

    pred_class_idx = model.predict(X_scaled)[0]
    pred_probs     = model.predict_proba(X_scaled)[0]
    pred_class     = CLASS_NAMES[pred_class_idx]

    voc_prob = pred_probs[1]
    if voc_prob >= VOC_ALERT_THRESHOLD and pred_class != 'VOC':
        pred_class     = 'VOC'
        pred_class_idx = 1

    risk_level   = RISK_LEVELS[pred_class]
    risk_factors = get_risk_explanation(engineer_features(pd.DataFrame([patient_data])), pred_probs)
    sms_alert    = format_sms_alert(patient_id, pred_class, voc_prob, risk_factors, timestamp)

    result = {
        'patient_id':          patient_id,
        'timestamp':           timestamp,
        'predicted_class':     pred_class,
        'risk_level':          risk_level,
        'probabilities': {
            'Stable': round(float(pred_probs[0]), 4),
            'VOC':    round(float(pred_probs[1]), 4),
            'Mimic':  round(float(pred_probs[2]), 4)
        },
        'voc_alert_triggered': voc_prob >= VOC_ALERT_THRESHOLD,
        'sms_alert':           sms_alert,
        'risk_factors':        [{'factor': f, 'severity': s, 'detail': d}
                                for f, s, d in risk_factors],
        'recommendation': _get_clinical_recommendation(pred_class, voc_prob, risk_factors)
    }

    return result


def _get_clinical_recommendation(predicted_class: str, voc_prob: float, factors: list) -> str:
    if predicted_class == 'VOC':
        return ("IMMEDIATE ACTION: Initiate VOC management protocol. "
                "IV fluids, analgesia (WHO pain ladder), oxygen supplementation if SpO2<94%. "
                "Monitor every 2 hours. Escalate to haematology if no improvement in 4 hours.")
    elif predicted_class == 'Mimic':
        return ("INVESTIGATE MIMICS: Order malaria RDT + thick film. "
                "Check typhoid serology if fever >5 days. "
                "Do not initiate VOC protocol until SCD confirmed as primary cause. "
                "Recheck SpO2 and temperature in 2 hours.")
    else:
        return ("ROUTINE MONITORING: Patient appears stable. "
                "Continue hydroxyurea if prescribed. Encourage oral hydration. "
                "Educate on VOC triggers. Scheduled follow-up in 2–4 weeks.")


if __name__ == '__main__':
    print("Loading model for inference demo...")
    model   = load_model()
    imputer, scaler = load_preprocessors()

    test_cases = [
        {
            'patient_id': 'NIG-SCD-0042',
            'age': 28, 'spo2': 87.5, 'skin_temp': 39.1, 'heart_rate': 118,
            'resp_rate': 28, 'hb': 6.5, 'wbc': 17.8, 'platelets': 195,
            'reticulocytes': 10.2, 'lactate': 3.4, 'pain_score': 9,
            'hydration': 0, 'recent_infection': 1, 'exertion': 1,
            'prior_voc_12mo': 4, 'hbss_genotype': 1, 'on_hydroxyurea': 0
        },
        {
            'patient_id': 'NIG-SCD-0107',
            'age': 34, 'spo2': 95.0, 'skin_temp': 38.3, 'heart_rate': 102,
            'resp_rate': 22, 'hb': 9.8, 'wbc': 14.5, 'platelets': 145,
            'reticulocytes': 4.1, 'lactate': 1.9, 'pain_score': 6,
            'hydration': 0, 'recent_infection': 1, 'exertion': 0,
            'prior_voc_12mo': 1, 'hbss_genotype': 0, 'on_hydroxyurea': 1
        },
        {
            'patient_id': 'NIG-SCD-0218',
            'age': 22, 'spo2': 98.2, 'skin_temp': 36.9, 'heart_rate': 78,
            'resp_rate': 17, 'hb': 8.9, 'wbc': 8.5, 'platelets': 310,
            'reticulocytes': 3.8, 'lactate': 1.0, 'pain_score': 1,
            'hydration': 1, 'recent_infection': 0, 'exertion': 0,
            'prior_voc_12mo': 0, 'hbss_genotype': 1, 'on_hydroxyurea': 1
        },
    ]

    case_labels = ["EXPECTED: Active VOC", "EXPECTED: Mimic", "EXPECTED: Stable"]
    print(f"\n{'═'*65}")
    print("INFERENCE DEMO — 3 Patient Cases")
    print(f"{'═'*65}")

    for case, label in zip(test_cases, case_labels):
        result = predict(case.copy(), model, imputer, scaler)
        print(f"\nPatient: {result['patient_id']}  [{label}]")
        print(f"  Prediction  : {result['predicted_class']} ({result['risk_level']})")
        print(f"  Probabilities: Stable={result['probabilities']['Stable']:.3f}  "
              f"VOC={result['probabilities']['VOC']:.3f}  "
              f"Mimic={result['probabilities']['Mimic']:.3f}")
        print(f"  VOC Alert   : {'YES ⚠️' if result['voc_alert_triggered'] else 'No'}")
        if result['risk_factors']:
            print(f"  Top Factor  : {result['risk_factors'][0]['detail']}")
        print(f"  SMS Alert   : {result['sms_alert']}")
        print(f"  Action      : {result['recommendation'][:80]}...")

    print(f"\n{'═'*65}")
    print("✓ Inference engine operational")

    out_path = ROOT / 'outputs' / 'inference_demo_results.json'
    demo_results = []
    for case, label in zip(test_cases, case_labels):
        r = predict(case.copy(), model, imputer, scaler)
        r['expected'] = label
        demo_results.append(r)

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.bool_,)):
                return bool(obj)
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            return super().default(obj)

    with open(out_path, 'w') as f:
        json.dump(demo_results, f, indent=2, cls=NumpyEncoder)
    print(f"✓ Demo results saved → {out_path}")