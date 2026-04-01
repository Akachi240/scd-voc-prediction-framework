"""
SCD VOC Dataset Generator
==========================
Generates synthetic but clinically grounded patient records for SCD patients
in Nigerian tertiary hospital settings. Reproduces real-world data challenges:
  - Missing values (incomplete chart digitization)
  - Sensor noise (MAX30102 in 35°C ward environments)
  - Class imbalance (VOC vs. mimics vs. stable)
  - Demographic patterns consistent with Nigerian SCD population

Labels:
  0 = Stable / not in crisis
  1 = Active VOC (vaso-occlusive crisis)
  2 = Clinical mimic (malaria-induced bone pain, typhoid, non-specific MSK pain)
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng = np.random.default_rng(SEED)

N_STABLE  = 900
N_VOC     = 600
N_MIMIC   = 500
N_TOTAL   = N_STABLE + N_VOC + N_MIMIC

def _noise(n, scale):
    """Gaussian noise scaled for ward sensor environment."""
    return rng.normal(0, scale, n)

def _missing(arr, rate):
    """Inject missing values at given rate."""
    mask = rng.random(len(arr)) < rate
    arr = arr.astype(float)
    arr[mask] = np.nan
    return arr

# ── Stable patients ──────────────────────────────────────────────────────────
def gen_stable(n):
    age        = rng.integers(5, 55, n).astype(float)
    spo2       = np.clip(rng.normal(97.5, 1.2, n) + _noise(n, 0.8), 90, 100)
    skin_temp  = np.clip(rng.normal(36.8, 0.4, n) + _noise(n, 0.3), 35.5, 38.5)
    heart_rate = np.clip(rng.normal(80, 10, n) + _noise(n, 3), 55, 115)
    resp_rate  = np.clip(rng.normal(18, 2, n),  12, 26)
    hb         = np.clip(rng.normal(8.5, 1.2, n),  6.0, 12.5)
    wbc        = np.clip(rng.normal(9.0, 2.5, n),  4.0, 18.0)
    platelets  = np.clip(rng.normal(280, 70, n),  100, 600)
    reticulocytes = np.clip(rng.normal(4.5, 1.5, n), 1.5, 12.0)
    lactate    = np.clip(rng.normal(1.1, 0.3, n),  0.5, 2.5)
    pain_score = rng.integers(0, 4, n).astype(float)
    hydration  = rng.choice([0,1], n, p=[0.15, 0.85]).astype(float)
    recent_infect = rng.choice([0,1], n, p=[0.85, 0.15]).astype(float)
    exertion   = rng.choice([0,1], n, p=[0.80, 0.20]).astype(float)
    prior_voc_12mo = rng.integers(0, 3, n).astype(float)
    hbss_genotype  = rng.choice([0,1], n, p=[0.30, 0.70]).astype(float)
    on_hydroxyurea = rng.choice([0,1], n, p=[0.60, 0.40]).astype(float)
    label = np.zeros(n, dtype=int)
    return dict(age=age, spo2=spo2, skin_temp=skin_temp, heart_rate=heart_rate,
                resp_rate=resp_rate, hb=hb, wbc=wbc, platelets=platelets,
                reticulocytes=reticulocytes, lactate=lactate, pain_score=pain_score,
                hydration=hydration, recent_infection=recent_infect, exertion=exertion,
                prior_voc_12mo=prior_voc_12mo, hbss_genotype=hbss_genotype,
                on_hydroxyurea=on_hydroxyurea, label=label)

# ── Active VOC patients ───────────────────────────────────────────────────────
def gen_voc(n):
    age        = rng.integers(5, 50, n).astype(float)
    spo2       = np.clip(rng.normal(91.0, 3.5, n) + _noise(n, 1.2), 75, 99)
    skin_temp  = np.clip(rng.normal(38.6, 0.8, n) + _noise(n, 0.5), 36.5, 41.5)
    heart_rate = np.clip(rng.normal(108, 15, n) + _noise(n, 4), 75, 155)
    resp_rate  = np.clip(rng.normal(24, 3, n),   16, 40)
    hb         = np.clip(rng.normal(7.0, 1.3, n),  4.5, 10.5)
    wbc        = np.clip(rng.normal(14.5, 4.0, n),  6.0, 30.0)
    platelets  = np.clip(rng.normal(200, 80, n),  80, 500)
    reticulocytes = np.clip(rng.normal(8.0, 2.5, n), 3.0, 20.0)
    lactate    = np.clip(rng.normal(2.8, 0.8, n),  1.2, 6.0)
    pain_score = np.clip(rng.normal(7.5, 1.8, n), 4, 10)
    hydration  = rng.choice([0,1], n, p=[0.70, 0.30]).astype(float)
    recent_infect = rng.choice([0,1], n, p=[0.45, 0.55]).astype(float)
    exertion   = rng.choice([0,1], n, p=[0.40, 0.60]).astype(float)
    prior_voc_12mo = np.clip(rng.integers(1, 8, n).astype(float), 1, 8)
    hbss_genotype  = rng.choice([0,1], n, p=[0.15, 0.85]).astype(float)
    on_hydroxyurea = rng.choice([0,1], n, p=[0.70, 0.30]).astype(float)
    label = np.ones(n, dtype=int)
    return dict(age=age, spo2=spo2, skin_temp=skin_temp, heart_rate=heart_rate,
                resp_rate=resp_rate, hb=hb, wbc=wbc, platelets=platelets,
                reticulocytes=reticulocytes, lactate=lactate, pain_score=pain_score,
                hydration=hydration, recent_infection=recent_infect, exertion=exertion,
                prior_voc_12mo=prior_voc_12mo, hbss_genotype=hbss_genotype,
                on_hydroxyurea=on_hydroxyurea, label=label)

# ── Clinical mimics ───────────────────────────────────────────────────────────
def gen_mimic(n):
    age        = rng.integers(5, 65, n).astype(float)
    spo2       = np.clip(rng.normal(95.5, 2.0, n) + _noise(n, 1.0), 88, 100)
    skin_temp  = np.clip(rng.normal(38.2, 0.9, n) + _noise(n, 0.5), 36.5, 41.0)
    heart_rate = np.clip(rng.normal(100, 14, n) + _noise(n, 4), 70, 145)
    resp_rate  = np.clip(rng.normal(21, 3, n),   14, 36)
    hb         = np.clip(rng.normal(9.5, 2.0, n),  5.0, 14.0)
    wbc        = np.clip(rng.normal(12.0, 4.5, n),  3.0, 28.0)
    platelets  = np.clip(rng.normal(160, 90, n),  40, 550)
    reticulocytes = np.clip(rng.normal(4.0, 2.0, n), 1.0, 12.0)
    lactate    = np.clip(rng.normal(1.8, 0.7, n),  0.6, 5.0)
    pain_score = np.clip(rng.normal(5.5, 2.2, n), 2, 10)
    hydration  = rng.choice([0,1], n, p=[0.45, 0.55]).astype(float)
    recent_infect = rng.choice([0,1], n, p=[0.20, 0.80]).astype(float)
    exertion   = rng.choice([0,1], n, p=[0.60, 0.40]).astype(float)
    prior_voc_12mo = rng.integers(0, 4, n).astype(float)
    hbss_genotype  = rng.choice([0,1], n, p=[0.50, 0.50]).astype(float)
    on_hydroxyurea = rng.choice([0,1], n, p=[0.65, 0.35]).astype(float)
    label = np.full(n, 2, dtype=int)
    return dict(age=age, spo2=spo2, skin_temp=skin_temp, heart_rate=heart_rate,
                resp_rate=resp_rate, hb=hb, wbc=wbc, platelets=platelets,
                reticulocytes=reticulocytes, lactate=lactate, pain_score=pain_score,
                hydration=hydration, recent_infection=recent_infect, exertion=exertion,
                prior_voc_12mo=prior_voc_12mo, hbss_genotype=hbss_genotype,
                on_hydroxyurea=on_hydroxyurea, label=label)

def build_dataset(missing_rate=0.08):
    """
    Combine all groups, inject realistic missingness, and return a DataFrame.
    missing_rate: fraction of sensor/lab values to set as NaN.
    """
    groups = [gen_stable(N_STABLE), gen_voc(N_VOC), gen_mimic(N_MIMIC)]
    dfs = []
    for g in groups:
        df = pd.DataFrame(g)
        sensor_lab_cols = ['spo2','skin_temp','heart_rate','resp_rate',
                           'hb','wbc','platelets','reticulocytes','lactate']
        for col in sensor_lab_cols:
            df[col] = _missing(df[col].values, missing_rate)
        dfs.append(df)

    full = pd.concat(dfs, ignore_index=True)
    full = full.sample(frac=1, random_state=SEED).reset_index(drop=True)
    full.insert(0, 'patient_id', [f'NIG-SCD-{str(i).zfill(4)}' for i in range(len(full))])
    return full

if __name__ == '__main__':
    out = Path(__file__).parent
    df = build_dataset(missing_rate=0.08)
    df.to_csv(out / 'scd_synthetic_records.csv', index=False)
    print(f"✓ Generated {len(df)} records")
    print(f"  Label distribution:\n{df['label'].value_counts().rename({0:'Stable',1:'VOC',2:'Mimic'})}")
    print(f"  Missing values per column:\n{df.isnull().sum()[df.isnull().sum()>0]}")
    print(f"  Saved → {out}/scd_synthetic_records.csv")