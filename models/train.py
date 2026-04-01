"""
SCD VOC Model Training Pipeline
=================================
Trains and evaluates a stacked ensemble for 3-class classification:
  Class 0: Stable SCD patient
  Class 1: Active Vaso-Occlusive Crisis (VOC)
  Class 2: Clinical Mimic (malaria bone pain / typhoid / non-specific MSK)

Architecture:
  - Random Forest      (handles non-linear interactions, robust to noise)
  - Gradient Boosting  (captures sequential patterns, high accuracy)
  - Logistic Regression (calibrated probabilities for clinical thresholds)
  - Stacking Ensemble  (combines all three via meta-learner)

Evaluation metrics tailored for clinical deployment:
  - Sensitivity/Recall for VOC (missing a crisis is worse than over-calling it)
  - Specificity for mimics (over-treating malaria with SCD protocols is harmful)
  - AUC-ROC per class (discriminability)
  - Confusion matrix (error pattern analysis)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, f1_score,
                              precision_recall_curve, average_precision_score)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATA_DIR    = ROOT / 'data'
MODEL_DIR   = ROOT / 'models'
OUTPUT_DIR  = ROOT / 'outputs'
REPORT_DIR  = ROOT / 'reports'
for d in [MODEL_DIR, OUTPUT_DIR, REPORT_DIR]:
    d.mkdir(exist_ok=True)

sys.path.insert(0, str(MODEL_DIR))
from feature_engineering import (FEATURE_COLS, ENGINEERED_COLS,
                                   engineer_features, build_preprocessing_pipeline)

CLASS_NAMES = {0: 'Stable', 1: 'VOC', 2: 'Mimic'}
COLORS      = {'Stable': '#2ecc71', 'VOC': '#e74c3c', 'Mimic': '#f39c12'}


# ──────────────────────────────────────────────────────────────────────────────
# 1. Load & Prepare Data
# ──────────────────────────────────────────────────────────────────────────────
def load_data():
    csv_path = DATA_DIR / 'scd_synthetic_records.csv'
    if not csv_path.exists():
        print("Generating synthetic dataset...")
        import subprocess
        subprocess.run([sys.executable, str(DATA_DIR / 'generate_data.py')], check=True)

    df = pd.read_csv(csv_path)
    print(f"\n{'='*60}")
    print("SCD VOC PREDICTION MODEL — TRAINING PIPELINE")
    print(f"{'='*60}")
    print(f"Dataset: {len(df)} records | {df['label'].nunique()} classes")
    print(f"Class distribution:")
    for k, v in df['label'].value_counts().sort_index().items():
        print(f"  {CLASS_NAMES[k]:8s}: {v:4d} ({v/len(df)*100:.1f}%)")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. Build Model
# ──────────────────────────────────────────────────────────────────────────────
def build_model():
    class_weights = {0: 1.0, 1: 2.5, 2: 1.5}

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        class_weight=class_weights,
        random_state=42,
        n_jobs=-1
    )

    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.85,
        random_state=42
    )

    lr = LogisticRegression(
        max_iter=1000,
        class_weight=class_weights,
        C=1.0,
        random_state=42
    )

    stack = StackingClassifier(
        estimators=[('rf', rf), ('gb', gb), ('lr', lr)],
        final_estimator=LogisticRegression(max_iter=500, random_state=42),
        cv=5,
        passthrough=False
    )

    return stack, rf, gb, lr


# ──────────────────────────────────────────────────────────────────────────────
# 3. Evaluation Helpers
# ──────────────────────────────────────────────────────────────────────────────
def compute_per_class_metrics(y_true, y_pred, y_prob):
    results = {}
    for cls in [0, 1, 2]:
        tp = ((y_true == cls) & (y_pred == cls)).sum()
        tn = ((y_true != cls) & (y_pred != cls)).sum()
        fp = ((y_true != cls) & (y_pred == cls)).sum()
        fn = ((y_true == cls) & (y_pred != cls)).sum()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        results[CLASS_NAMES[cls]] = {
            'Sensitivity (Recall)': sensitivity,
            'Specificity':          specificity,
            'PPV (Precision)':      ppv,
            'NPV':                  npv,
            'F1 Score':             f1_score(y_true == cls, y_pred == cls)
        }
    return results


# ──────────────────────────────────────────────────────────────────────────────
# 4. Visualisations
# ──────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, model_name, ax):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1)[:, np.newaxis] * 100
    labels = ['Stable', 'VOC', 'Mimic']
    annot = np.array([[f'{cm[i,j]}\n({cm_pct[i,j]:.1f}%)'
                       for j in range(3)] for i in range(3)])
    sns.heatmap(cm_pct, annot=annot, fmt='', cmap='RdYlGn_r',
                xticklabels=labels, yticklabels=labels, ax=ax,
                vmin=0, vmax=100, linewidths=0.5, linecolor='white',
                cbar_kws={'label': 'Row %'})
    ax.set_title(f'{model_name}\nConfusion Matrix', fontsize=11, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=9)
    ax.set_xlabel('Predicted Label', fontsize=9)


def plot_roc_curves(y_true, y_prob, ax):
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    class_colors = ['#2ecc71', '#e74c3c', '#f39c12']
    for i, (cls_name, color) in enumerate(zip(['Stable', 'VOC', 'Mimic'], class_colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, color=color, lw=2, label=f'{cls_name} (AUC={auc:.3f})')
    ax.plot([0,1],[0,1], 'k--', lw=1, alpha=0.5)
    ax.set_xlabel('False Positive Rate', fontsize=9)
    ax.set_ylabel('True Positive Rate', fontsize=9)
    ax.set_title('ROC Curves — Stacking Ensemble', fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)


def plot_feature_importance(rf_model, feature_names, ax):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[-15:]
    colors_bar = ['#e74c3c' if 'spo2' in feature_names[i] or
                  'stress' in feature_names[i] or
                  'hypoxia' in feature_names[i] or
                  'haem' in feature_names[i]
                  else '#3498db' for i in indices]
    ax.barh(range(len(indices)), importances[indices], color=colors_bar, edgecolor='white')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i].replace('_', ' ').title() for i in indices], fontsize=8)
    ax.set_xlabel('Feature Importance', fontsize=9)
    ax.set_title('Top 15 Predictive Features\n(Random Forest)', fontsize=11, fontweight='bold')
    ax.grid(True, axis='x', alpha=0.3)


def plot_class_probability_dist(y_true, y_prob, ax):
    voc_probs = y_prob[:, 1]
    for cls, color in zip([0, 1, 2], ['#2ecc71', '#e74c3c', '#f39c12']):
        mask = y_true == cls
        ax.hist(voc_probs[mask], bins=30, alpha=0.6, color=color,
                label=CLASS_NAMES[cls], density=True, edgecolor='white')
    ax.axvline(0.5, color='black', linestyle='--', lw=1.5, label='Decision threshold (0.5)')
    ax.set_xlabel('Predicted VOC Probability', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.set_title('VOC Probability Distribution\nby True Class', fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)


def generate_report_figure(y_test, y_pred_stack, y_prob_stack,
                            rf_model, feature_names, metrics_dict):
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor('#0d1117')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    style = {'text.color': 'white', 'axes.facecolor': '#161b22',
             'axes.edgecolor': '#30363d', 'axes.labelcolor': 'white',
             'xtick.color': 'white', 'ytick.color': 'white',
             'grid.color': '#30363d', 'figure.facecolor': '#0d1117'}

    with plt.rc_context(style):
        fig.text(0.5, 0.97,
                 'SCD Vaso-Occlusive Crisis — AI Prediction Framework\nModel Evaluation Report',
                 ha='center', va='top', fontsize=16, fontweight='bold',
                 color='white', linespacing=1.5)
        fig.text(0.5, 0.935,
                 'Nigerian Tertiary Hospital Setting  |  Proof of Concept',
                 ha='center', va='top', fontsize=10, color='#8b949e', style='italic')

        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[0, 2])
        plot_confusion_matrix(y_test, y_pred_stack, 'Stacking Ensemble', ax1)
        ax2.axis('off')
        ax3.axis('off')

        table_data = []
        for cls_name, mets in metrics_dict.items():
            row = [cls_name,
                   f"{mets['Sensitivity (Recall)']:.3f}",
                   f"{mets['Specificity']:.3f}",
                   f"{mets['PPV (Precision)']:.3f}",
                   f"{mets['NPV']:.3f}",
                   f"{mets['F1 Score']:.3f}"]
            table_data.append(row)

        col_labels = ['Class', 'Sensitivity', 'Specificity', 'PPV', 'NPV', 'F1']
        tbl = ax2.table(cellText=table_data, colLabels=col_labels,
                        loc='center', cellLoc='center')
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 2.0)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_facecolor('#161b22' if row % 2 == 0 else '#21262d')
            cell.set_edgecolor('#30363d')
            cell.set_text_props(color='white')
            if row == 0:
                cell.set_facecolor('#e74c3c')
                cell.set_text_props(color='white', weight='bold')
        ax2.set_title('Clinical Performance Metrics\n(Test Set)', fontsize=11,
                      fontweight='bold', color='white', pad=80)

        voc_sens = metrics_dict['VOC']['Sensitivity (Recall)']
        mimic_spec = metrics_dict['Mimic']['Specificity']
        overall_acc = (y_pred_stack == y_test).mean()
        stats = [
            ('Overall Accuracy', f'{overall_acc*100:.1f}%', '#3498db'),
            ('VOC Sensitivity', f'{voc_sens*100:.1f}%', '#e74c3c'),
            ('Mimic Specificity', f'{mimic_spec*100:.1f}%', '#f39c12'),
        ]
        for i, (label, value, color) in enumerate(stats):
            y_pos = 0.72 - i * 0.28
            ax3.text(0.5, y_pos + 0.10, value, transform=ax3.transAxes,
                     ha='center', va='center', fontsize=28, fontweight='bold', color=color)
            ax3.text(0.5, y_pos - 0.02, label, transform=ax3.transAxes,
                     ha='center', va='center', fontsize=9, color='#8b949e')
        ax3.set_title('Key Clinical Indicators', fontsize=11,
                      fontweight='bold', color='white', pad=10)

        ax4 = fig.add_subplot(gs[1, 0:2])
        ax5 = fig.add_subplot(gs[1, 2])
        plot_roc_curves(y_test, y_prob_stack, ax4)
        plot_feature_importance(rf_model, np.array(feature_names), ax5)

        ax6 = fig.add_subplot(gs[2, 0:2])
        ax7 = fig.add_subplot(gs[2, 2])
        plot_class_probability_dist(y_test, y_prob_stack, ax6)
        ax7.axis('off')
        ax7.text(0.05, 0.95, 'Framework Summary', transform=ax7.transAxes,
                 fontsize=11, fontweight='bold', color='white', va='top')
        summary_lines = [
            '• 3-class SCD classification: Stable / VOC / Mimic',
            '• Sensor inputs: SpO₂ (MAX30102) + thermistor',
            '• Lab inputs: FBC, lactate, reticulocytes',
            '• Clinical inputs: pain score, hydration, history',
            '• Missing data: KNN imputation (k=7)',
            '• Class imbalance: weighted loss functions',
            '• Delivery: SMS/USSD alert system (no smartphone)',
            '• Target: Nigerian tertiary/secondary hospitals',
            '• Framework: Python 3.12 + scikit-learn 1.8',
        ]
        for i, line in enumerate(summary_lines):
            ax7.text(0.05, 0.82 - i * 0.085, line, transform=ax7.transAxes,
                     fontsize=8.5, color='#c9d1d9', va='top')

    out_path = REPORT_DIR / 'model_evaluation_report.png'
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  ✓ Evaluation report saved → {out_path}")
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# 5. Main Training Loop
# ──────────────────────────────────────────────────────────────────────────────
def train():
    df = load_data()

    print(f"\n[1/5] Feature Engineering...")
    df = engineer_features(df)
    all_cols = FEATURE_COLS + ENGINEERED_COLS
    X = df[all_cols]
    y = df['label'].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train: {len(y_train)} | Test: {len(y_test)}")

    print(f"\n[2/5] Preprocessing (KNN Imputation + Scaling)...")
    X_train, feature_names = build_preprocessing_pipeline(X_train_raw, MODEL_DIR)

    from feature_engineering import apply_preprocessing
    X_test, _ = apply_preprocessing(X_test_raw, MODEL_DIR)

    print(f"\n[3/5] Training Stacking Ensemble...")
    stack, rf, gb, lr = build_model()

    rf_solo = RandomForestClassifier(n_estimators=300, max_depth=12,
                                     class_weight={0:1.0,1:2.5,2:1.5},
                                     random_state=42, n_jobs=-1)
    rf_solo.fit(X_train, y_train)

    cv_scores = cross_val_score(rf_solo, X_train, y_train,
                                cv=StratifiedKFold(5), scoring='f1_macro', n_jobs=-1)
    print(f"  RF 5-fold CV F1-macro: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    stack.fit(X_train, y_train)

    print(f"\n[4/5] Evaluating on Hold-Out Test Set...")
    y_pred  = stack.predict(X_test)
    y_prob  = stack.predict_proba(X_test)

    metrics = compute_per_class_metrics(y_test, y_pred, y_prob)
    print(f"\n  {'─'*50}")
    print(f"  {'Class':<10} {'Sensitivity':>12} {'Specificity':>12} {'F1':>8}")
    print(f"  {'─'*50}")
    for cls_name, m in metrics.items():
        print(f"  {cls_name:<10} {m['Sensitivity (Recall)']:>12.3f} {m['Specificity']:>12.3f} {m['F1 Score']:>8.3f}")
    print(f"  {'─'*50}")

    y_bin = label_binarize(y_test, classes=[0,1,2])
    macro_auc = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='macro')
    print(f"  Macro AUC-ROC: {macro_auc:.4f}")
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Stable','VOC','Mimic'], digits=3))

    print(f"\n[5/5] Saving Models & Generating Report...")
    joblib.dump(stack,   MODEL_DIR / 'scd_voc_stacking_model.pkl')
    joblib.dump(rf_solo, MODEL_DIR / 'scd_voc_rf_model.pkl')
    print(f"  ✓ Models saved to {MODEL_DIR}")

    results_df = X_test_raw.copy()
    results_df['true_label']      = y_test
    results_df['predicted_label'] = y_pred
    results_df['prob_stable']     = y_prob[:, 0]
    results_df['prob_voc']        = y_prob[:, 1]
    results_df['prob_mimic']      = y_prob[:, 2]
    results_df['predicted_class'] = [CLASS_NAMES[p] for p in y_pred]
    results_df.to_csv(OUTPUT_DIR / 'test_predictions.csv', index=False)
    print(f"  ✓ Predictions saved → {OUTPUT_DIR}/test_predictions.csv")

    generate_report_figure(y_test, y_pred, y_prob, rf_solo, feature_names, metrics)

    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    return stack, metrics, macro_auc


if __name__ == '__main__':
    train()