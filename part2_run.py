"""
Part 2 - Bias Audit: Who Does the Model Hurt?
"""
import os, warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, f1_score)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "baseline")

print("=" * 60)
print("PART 2: BIAS AUDIT")
print("=" * 60)

# ============================================================
# 1. Load eval data and model
# ============================================================
print("\n[1/5] Loading evaluation data and model...")
eval_df = pd.read_csv(os.path.join(BASE_DIR, "eval_subset.csv"))
print(f"  Eval subset: {len(eval_df):,} rows")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# Load best threshold
thresh_path = os.path.join(REPORTS_DIR, 'best_threshold.txt')
if os.path.exists(thresh_path):
    with open(thresh_path) as f:
        THRESHOLD = float(f.read().strip())
else:
    THRESHOLD = 0.5
print(f"  Using threshold: {THRESHOLD}")

# ============================================================
# 2. Get predictions on eval set
# ============================================================
print("\n[2/5] Running predictions...")

class SimpleDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=128):
        self.encodings = tokenizer(
            texts.tolist(), truncation=True, padding='max_length',
            max_length=max_length, return_tensors='pt'
        )
    def __len__(self):
        return len(self.encodings['input_ids'])
    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}

dataset = SimpleDataset(eval_df['comment_text'].fillna(''), tokenizer)
loader = DataLoader(dataset, batch_size=64, shuffle=False)

all_probs = []
with torch.no_grad():
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs)

eval_df['prob'] = all_probs
eval_df['pred'] = (eval_df['prob'] >= THRESHOLD).astype(int)
eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)

# ============================================================
# 3. Construct cohorts
# ============================================================
print("\n[3/5] Constructing cohorts...")

# Handle missing identity columns
for col in ['black', 'white']:
    if col not in eval_df.columns:
        eval_df[col] = 0.0
    eval_df[col] = eval_df[col].fillna(0.0)

high_black = eval_df[eval_df['black'] >= 0.5].copy()
reference = eval_df[(eval_df['black'] < 0.1) & (eval_df['white'] >= 0.5)].copy()

print(f"  High-black cohort: {len(high_black)} rows")
print(f"    Toxic rate: {high_black['label'].mean():.4f}")
print(f"  Reference cohort (white): {len(reference)} rows")
print(f"    Toxic rate: {reference['label'].mean():.4f}")

if len(high_black) < 50:
    print("  WARNING: High-black cohort has fewer than 50 rows. Check filtering logic.")
if len(reference) < 50:
    print("  WARNING: Reference cohort has fewer than 50 rows. Check filtering logic.")

# ============================================================
# 4. Compute fairness metrics
# ============================================================
print("\n[4/5] Computing fairness metrics...")

def compute_cohort_metrics(cohort_df, name):
    y_true = cohort_df['label'].values
    y_pred = cohort_df['pred'].values
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    print(f"\n  --- {name} ---")
    print(f"  Size: {len(cohort_df)}")
    print(f"  TPR (Recall):  {tpr:.4f}")
    print(f"  FPR:           {fpr:.4f}")
    print(f"  FNR:           {fnr:.4f}")
    print(f"  Precision:     {precision:.4f}")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    
    return {'name': name, 'tpr': tpr, 'fpr': fpr, 'fnr': fnr,
            'precision': precision, 'cm': cm, 'size': len(cohort_df)}

m_black = compute_cohort_metrics(high_black, "High-Black Cohort")
m_ref = compute_cohort_metrics(reference, "Reference Cohort (White)")

# Disparate Impact
di = m_black['fpr'] / m_ref['fpr'] if m_ref['fpr'] > 0 else float('inf')
print(f"\n  Disparate Impact (FPR ratio): {di:.4f}")
if di > 1.0:
    print(f"  >>> Model over-flags the high-black cohort by {di:.2f}x")

# AIF360 metrics
print("\n  --- AIF360 Metrics ---")
# Combine cohorts for AIF360
combined = pd.concat([high_black.assign(group=1), reference.assign(group=0)])
if len(combined) > 0:
    aif_dataset = BinaryLabelDataset(
        df=combined[['label', 'group']].copy(),
        label_names=['label'],
        protected_attribute_names=['group'],
        favorable_label=0,
        unfavorable_label=1,
    )
    aif_pred = aif_dataset.copy()
    aif_pred.labels = combined['pred'].values.reshape(-1, 1)
    
    metric = ClassificationMetric(
        aif_dataset, aif_pred,
        unprivileged_groups=[{'group': 1}],
        privileged_groups=[{'group': 0}]
    )
    
    spd = metric.statistical_parity_difference()
    eod = metric.equal_opportunity_difference()
    print(f"  Statistical Parity Difference: {spd:.4f}")
    print(f"  Equal Opportunity Difference:  {eod:.4f}")
else:
    spd, eod = 0, 0
    print("  Could not compute AIF360 metrics (empty cohorts)")

# ============================================================
# 5. Visualizations
# ============================================================
print("\n[5/5] Creating visualizations...")

# Grouped bar chart: TPR, FPR, FNR
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
metrics_names = ['TPR', 'FPR', 'FNR']
black_vals = [m_black['tpr'], m_black['fpr'], m_black['fnr']]
ref_vals = [m_ref['tpr'], m_ref['fpr'], m_ref['fnr']]

x = np.arange(len(metrics_names))
width = 0.35
bars1 = ax.bar(x - width/2, black_vals, width, label='High-Black Cohort', color='#e74c3c', alpha=0.8)
bars2 = ax.bar(x + width/2, ref_vals, width, label='Reference Cohort (White)', color='#3498db', alpha=0.8)

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Rate', fontsize=12)
ax.set_title('Fairness Metrics by Cohort', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', fontsize=10)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
            f'{bar.get_height():.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part2_fairness_bar_chart.png'), dpi=150)
plt.close()
print("  Saved part2_fairness_bar_chart.png")

# Confusion matrices for each cohort
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, m, title in zip(axes, [m_black, m_ref],
                         ['High-Black Cohort', 'Reference Cohort (White)']):
    ConfusionMatrixDisplay(m['cm'], display_labels=['Non-toxic', 'Toxic']).plot(ax=ax, cmap='Blues')
    ax.set_title(f'Confusion Matrix - {title}\n(n={m["size"]})', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part2_confusion_matrices.png'), dpi=150)
plt.close()
print("  Saved part2_confusion_matrices.png")

# Summary table
print("\n" + "=" * 70)
print("BIAS AUDIT SUMMARY TABLE")
print("=" * 70)
print(f"  {'Metric':<35} {'High-Black':>12} {'Reference':>12} {'Diff':>10}")
print(f"  {'-'*69}")
print(f"  {'TPR (True Positive Rate)':<35} {m_black['tpr']:>12.4f} {m_ref['tpr']:>12.4f} {m_black['tpr']-m_ref['tpr']:>10.4f}")
print(f"  {'FPR (False Positive Rate)':<35} {m_black['fpr']:>12.4f} {m_ref['fpr']:>12.4f} {m_black['fpr']-m_ref['fpr']:>10.4f}")
print(f"  {'FNR (False Negative Rate)':<35} {m_black['fnr']:>12.4f} {m_ref['fnr']:>12.4f} {m_black['fnr']-m_ref['fnr']:>10.4f}")
print(f"  {'Precision':<35} {m_black['precision']:>12.4f} {m_ref['precision']:>12.4f} {m_black['precision']-m_ref['precision']:>10.4f}")
print(f"  {'Disparate Impact (FPR ratio)':<35} {di:>12.4f}")
print(f"  {'Statistical Parity Difference':<35} {spd:>12.4f}")
print(f"  {'Equal Opportunity Difference':<35} {eod:>12.4f}")

print(f"\n  Key Finding:")
if di > 1.2:
    print(f"  The model over-flags the high-black cohort with a disparate impact of {di:.2f}x.")
    print(f"  This means non-toxic comments associated with Black identity are {di:.2f}x more")
    print(f"  likely to be incorrectly flagged compared to the reference cohort.")

# Save metrics
metrics_dict = {
    'high_black_tpr': m_black['tpr'], 'high_black_fpr': m_black['fpr'],
    'high_black_fnr': m_black['fnr'], 'high_black_precision': m_black['precision'],
    'ref_tpr': m_ref['tpr'], 'ref_fpr': m_ref['fpr'],
    'ref_fnr': m_ref['fnr'], 'ref_precision': m_ref['precision'],
    'disparate_impact': di, 'spd': spd, 'eod': eod,
}
np.savez(os.path.join(REPORTS_DIR, 'part2_metrics.npz'), **metrics_dict)

print("\n" + "=" * 60)
print("PART 2 COMPLETE")
print("=" * 60)
