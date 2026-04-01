"""
SCD VOC AI Framework — Master Pipeline Runner
===============================================
Runs the complete proof-of-concept pipeline:
  1. Generate synthetic patient dataset
  2. Train + evaluate stacking ensemble model
  3. Run inference demo on 3 representative cases
  4. Print final summary

Usage:
    python run_pipeline.py

Outputs (in /outputs/ and /reports/):
  - scd_synthetic_records.csv         : Synthetic training data
  - scd_voc_stacking_model.pkl        : Trained ensemble model
  - test_predictions.csv              : Model predictions on hold-out test set
  - model_evaluation_report.png       : Visual evaluation report
  - inference_demo_results.json       : 3 patient case predictions
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'data'))
sys.path.insert(0, str(ROOT / 'models'))


def separator(title=''):
    w = 62
    if title:
        side = (w - len(title) - 2) // 2
        print(f"\n{'═'*side} {title} {'═'*(w - side - len(title) - 2)}")
    else:
        print(f"\n{'═'*w}")


def main():
    t0 = time.time()

    separator("SCD VOC AI PREDICTION FRAMEWORK")
    print("  Nigeria Prize for Science & Innovation 2026")
    print("  Vaso-Occlusive Crisis Prediction in Low-Resource Settings")
    separator()

    # ── Step 1: Generate Data ──────────────────────────────────────────────────
    separator("STEP 1: Synthetic Dataset Generation")
    from generate_data import build_dataset
    df = build_dataset(missing_rate=0.08)
    out_csv = ROOT / 'data' / 'scd_synthetic_records.csv'
    df.to_csv(out_csv, index=False)
    print(f"  Records generated : {len(df)}")
    print(f"  Stable            : {(df.label==0).sum()}")
    print(f"  VOC               : {(df.label==1).sum()}")
    print(f"  Clinical Mimics   : {(df.label==2).sum()}")
    print(f"  Missing values    : {df.isnull().sum().sum()} cells ({df.isnull().mean().mean()*100:.1f}% avg per column)")
    print(f"  Saved             : {out_csv}")

    # ── Step 2: Train Model ────────────────────────────────────────────────────
    separator("STEP 2: Model Training & Evaluation")
    from train import train
    model, metrics, macro_auc = train()

    # ── Step 3: Inference Demo ─────────────────────────────────────────────────
    separator("STEP 3: Inference Engine Demo")
    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / 'models' / 'inference.py')],
        capture_output=False
    )

    # ── Final Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    separator("PIPELINE COMPLETE")
    print(f"  Total runtime     : {elapsed:.1f}s")
    print(f"  Macro AUC-ROC     : {macro_auc:.4f}")
    print(f"  VOC Sensitivity   : {metrics['VOC']['Sensitivity (Recall)']:.3f}")
    print(f"  Mimic Specificity : {metrics['Mimic']['Specificity']:.3f}")
    print(f"\n  Output files:")
    for f in (ROOT / 'outputs').iterdir():
        print(f"    → outputs/{f.name}")
    for f in (ROOT / 'reports').iterdir():
        print(f"    → reports/{f.name}")
    for f in (ROOT / 'models').glob('*.pkl'):
        print(f"    → models/{f.name}")
    separator()
    print("  ✓ Proof of concept pipeline complete.")
    print("  Ready for submission: Nigeria Prize for Science & Innovation 2026")
    separator()


if __name__ == '__main__':
    main()