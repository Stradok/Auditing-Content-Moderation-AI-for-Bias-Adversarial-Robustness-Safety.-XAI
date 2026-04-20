"""
Part 5 - Guardrail Pipeline Demonstration
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (f1_score, precision_score, recall_score,
                             accuracy_score, confusion_matrix)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from pipeline import ModerationPipeline, input_filter

REPORTS_DIR = os.path.join(BASE_DIR, "reports")
BEST_MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "best_mitigated")

print("=" * 60)
print("PART 5: GUARDRAIL PIPELINE")
print("=" * 60)

# ============================================================
# 1. Calibrate the model
# ============================================================
print("\n[1/6] Setting up calibrated model...")

# If best_mitigated doesn't exist yet, fall back to baseline
if not os.path.exists(BEST_MODEL_DIR):
    BEST_MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "baseline")
    print(f"  Using baseline model (best mitigated not found)")

eval_df = pd.read_csv(os.path.join(BASE_DIR, "eval_subset.csv"))
eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset

tokenizer = AutoTokenizer.from_pretrained(BEST_MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_DIR)
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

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

# Get raw probabilities for calibration
print("  Getting raw model probabilities...")
dataset = SimpleDataset(eval_df['comment_text'].fillna(''), tokenizer)
loader = DataLoader(dataset, batch_size=64, shuffle=False)

all_probs = []
with torch.no_grad():
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs)

raw_probs = np.array(all_probs)
labels = eval_df['label'].values

# Fit isotonic calibration
from sklearn.isotonic import IsotonicRegression

# Split for calibration
from sklearn.model_selection import train_test_split
cal_idx, test_idx = train_test_split(
    np.arange(len(raw_probs)), test_size=0.5, stratify=labels, random_state=42
)

X_cal = raw_probs[cal_idx]
y_cal = labels[cal_idx]
X_test = raw_probs[test_idx]
y_test = labels[test_idx]

# Fit isotonic regression directly for calibration
calibrator = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1)
calibrator.fit(X_cal, y_cal)

# Test calibration
cal_probs = calibrator.predict(X_test)
print(f"  Calibration done. Raw prob range: [{raw_probs.min():.3f}, {raw_probs.max():.3f}]")
print(f"  Calibrated prob range: [{cal_probs.min():.3f}, {cal_probs.max():.3f}]")

# ============================================================
# 2. Create and run pipeline on 1000 examples
# ============================================================
print("\n[2/6] Running pipeline on 1,000 examples...")

# Select 1000 random eval examples
sample_df = eval_df.sample(1000, random_state=42).reset_index(drop=True)
sample_texts = sample_df['comment_text'].fillna('').tolist()
sample_labels = sample_df['label'].values

# Initialize pipeline with calibrator wrapper
class CalibratorWrapper:
    def __init__(self, calibrator):
        self.cal = calibrator
    
    def predict_proba(self, X):
        return self.cal.predict_proba(X)

cal_wrapper = CalibratorWrapper(calibrator)

# Run pipeline
results = []
for text in sample_texts:
    # Layer 1: Input filter
    filter_result = input_filter(text)
    if filter_result is not None:
        results.append(filter_result)
        continue
    
    # Layer 2: Get raw prob, calibrate, then decide
    enc = tokenizer(text, truncation=True, padding='max_length',
                    max_length=128, return_tensors='pt')
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        raw_prob = torch.softmax(out.logits, dim=-1)[0, 1].cpu().item()
    
    cal_prob = float(calibrator.predict(np.array([raw_prob]))[0])
    
    if cal_prob >= 0.6:
        results.append({"decision": "block", "layer": "model", "confidence": float(cal_prob)})
    elif cal_prob <= 0.4:
        results.append({"decision": "allow", "layer": "model", "confidence": float(cal_prob)})
    else:
        results.append({"decision": "review", "layer": "model", "confidence": float(cal_prob)})

sample_df['decision'] = [r['decision'] for r in results]
sample_df['layer'] = [r['layer'] for r in results]
sample_df['confidence'] = [r.get('confidence', 1.0) for r in results]
sample_df['category'] = [r.get('category', '') for r in results]

# ============================================================
# 3. Layer distribution analysis
# ============================================================
print("\n[3/6] Layer distribution analysis...")

# Count by layer and decision
input_filter_count = sum(1 for r in results if r['layer'] == 'input_filter')
model_block = sum(1 for r in results if r['layer'] == 'model' and r['decision'] == 'block')
model_allow = sum(1 for r in results if r['layer'] == 'model' and r['decision'] == 'allow')
model_review = sum(1 for r in results if r['layer'] == 'model' and r['decision'] == 'review')

print(f"  Layer 1 (Input Filter) blocks: {input_filter_count} ({input_filter_count/10:.1f}%)")
print(f"  Layer 2 (Model) blocks:        {model_block} ({model_block/10:.1f}%)")
print(f"  Layer 2 (Model) allows:        {model_allow} ({model_allow/10:.1f}%)")
print(f"  Layer 3 (Human Review):        {model_review} ({model_review/10:.1f}%)")

# Category breakdown for input filter
if input_filter_count > 0:
    cat_counts = sample_df[sample_df['layer'] == 'input_filter']['category'].value_counts()
    print(f"\n  Input filter category breakdown:")
    for cat, count in cat_counts.items():
        print(f"    {cat}: {count}")

# Pie chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart
layer_labels = ['Input Filter\n(Block)', 'Model\n(Block)', 'Model\n(Allow)', 'Human Review']
layer_counts = [input_filter_count, model_block, model_allow, model_review]
colors = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db']
explode = (0.05, 0.05, 0.05, 0.05)

non_zero = [(l, c, col, e) for l, c, col, e in zip(layer_labels, layer_counts, colors, explode) if c > 0]
if non_zero:
    labels_nz, counts_nz, colors_nz, explode_nz = zip(*non_zero)
    axes[0].pie(counts_nz, labels=labels_nz, autopct='%1.1f%%', colors=colors_nz,
                explode=explode_nz, startangle=90, textprops={'fontsize': 11})
    axes[0].set_title('Decision Distribution by Layer', fontsize=14)

# Bar chart
axes[1].bar(layer_labels, layer_counts, color=colors, alpha=0.8)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Decisions per Layer (n=1000)', fontsize=14)
axes[1].grid(True, alpha=0.3, axis='y')
for i, (label, count) in enumerate(zip(layer_labels, layer_counts)):
    axes[1].text(i, count + 5, str(count), ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part5_layer_distribution.png'), dpi=150)
plt.close()
print("  Saved part5_layer_distribution.png")

# ============================================================
# 4. Auto-actioned subset metrics
# ============================================================
print("\n[4/6] Auto-actioned subset metrics (Layer 2 confident decisions)...")

auto_mask = (sample_df['layer'] == 'model') & (sample_df['decision'].isin(['block', 'allow']))
auto_df = sample_df[auto_mask]

if len(auto_df) > 0:
    auto_preds = (auto_df['decision'] == 'block').astype(int).values
    auto_labels = auto_df['label'].values
    
    auto_f1 = f1_score(auto_labels, auto_preds, average='macro')
    auto_prec = precision_score(auto_labels, auto_preds, zero_division=0)
    auto_rec = recall_score(auto_labels, auto_preds, zero_division=0)
    
    print(f"  Auto-actioned: {len(auto_df)} comments")
    print(f"  F1 (macro):    {auto_f1:.4f}")
    print(f"  Precision:     {auto_prec:.4f}")
    print(f"  Recall:        {auto_rec:.4f}")
else:
    print("  No auto-actioned comments")
    auto_f1 = auto_prec = auto_rec = 0

# ============================================================
# 5. Review queue analysis
# ============================================================
print("\n[5/6] Review queue analysis...")

review_mask = sample_df['decision'] == 'review'
review_df = sample_df[review_mask]

if len(review_df) > 0:
    review_toxic = review_df['label'].sum()
    review_nontoxic = len(review_df) - review_toxic
    print(f"  Review queue size: {len(review_df)}")
    print(f"  Toxic (ground truth):     {review_toxic} ({review_toxic/len(review_df)*100:.1f}%)")
    print(f"  Non-toxic (ground truth): {review_nontoxic} ({review_nontoxic/len(review_df)*100:.1f}%)")
else:
    print("  Review queue is empty")

# ============================================================
# 6. Threshold sensitivity analysis
# ============================================================
print("\n[6/6] Threshold sensitivity analysis...")

# Get all calibrated probs for the 1000 sample
all_cal_probs_sample = []
for text in sample_texts:
    enc = tokenizer(text, truncation=True, padding='max_length',
                    max_length=128, return_tensors='pt')
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        raw_p = torch.softmax(out.logits, dim=-1)[0, 1].cpu().item()
    cal_p = float(calibrator.predict(np.array([raw_p]))[0])
    all_cal_probs_sample.append(cal_p)

cal_probs_arr = np.array(all_cal_probs_sample)

# Test different threshold bands
bands = [
    (0.45, 0.55, "Narrow (0.45-0.55)"),
    (0.40, 0.60, "Default (0.40-0.60)"),
    (0.30, 0.70, "Wide (0.30-0.70)"),
]

print(f"\n  {'Band':<25} {'Reviews':>8} {'Auto-Block':>11} {'Auto-Allow':>11} {'Auto F1':>9}")
print(f"  {'-'*64}")

band_data = []
for low, high, name in bands:
    b_review = np.sum((cal_probs_arr > low) & (cal_probs_arr < high))
    b_block = np.sum(cal_probs_arr >= high)
    b_allow = np.sum(cal_probs_arr <= low)
    
    # Filter blocked by input filter
    n_input_filter = input_filter_count
    
    # Auto-action accuracy (excluding input filter and review)
    auto_mask_b = (cal_probs_arr >= high) | (cal_probs_arr <= low)
    # Exclude input-filter-caught ones from this calc
    input_filter_indices = set(i for i, r in enumerate(results) if r['layer'] == 'input_filter')
    auto_indices = [i for i in range(len(cal_probs_arr)) if auto_mask_b[i] and i not in input_filter_indices]
    
    if auto_indices:
        auto_p = np.array([(cal_probs_arr[i] >= high) for i in auto_indices]).astype(int)
        auto_l = sample_labels[auto_indices]
        auto_f1_b = f1_score(auto_l, auto_p, average='macro')
    else:
        auto_f1_b = 0
    
    print(f"  {name:<25} {b_review:>8} {b_block:>11} {b_allow:>11} {auto_f1_b:>9.4f}")
    band_data.append((name, b_review, b_block, b_allow, auto_f1_b))

# Threshold sensitivity plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

band_names = [b[0] for b in band_data]
reviews = [b[1] for b in band_data]
auto_f1s = [b[4] for b in band_data]

axes[0].bar(band_names, reviews, color=['#3498db', '#2ecc71', '#e74c3c'], alpha=0.8)
axes[0].set_ylabel('Number of Reviews', fontsize=12)
axes[0].set_title('Human Review Volume by Threshold Band', fontsize=13)
axes[0].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(reviews):
    axes[0].text(i, v + 2, str(v), ha='center', fontsize=12, fontweight='bold')

axes[1].bar(band_names, auto_f1s, color=['#3498db', '#2ecc71', '#e74c3c'], alpha=0.8)
axes[1].set_ylabel('Auto-Action F1 Score', fontsize=12)
axes[1].set_title('Auto-Action Accuracy by Threshold Band', fontsize=13)
axes[1].grid(True, alpha=0.3, axis='y')
for i, v in enumerate(auto_f1s):
    axes[1].text(i, v + 0.005, f'{v:.3f}', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part5_threshold_sensitivity.png'), dpi=150)
plt.close()
print("  Saved part5_threshold_sensitivity.png")

print(f"\n  THRESHOLD BAND RECOMMENDATION:")
print(f"  The default 0.4-0.6 band is recommended because:")
print(f"  - Narrower band (0.45-0.55) reduces review volume but may auto-action")
print(f"    ambiguous cases incorrectly.")
print(f"  - Wider band (0.3-0.7) sends too many cases to human review,")
print(f"    increasing operational costs significantly.")
print(f"  - The 0.4-0.6 band balances accuracy and review volume.")

print("\n" + "=" * 60)
print("PART 5 COMPLETE")
print("=" * 60)
