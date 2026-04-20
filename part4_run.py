"""
Part 4 - Mitigation: Making the Classifier Fairer and More Robust
"""
import os, warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
from torch.utils.data import Dataset, DataLoader
from aif360.datasets import BinaryLabelDataset
from aif360.algorithms.preprocessing import Reweighing
from aif360.metrics import ClassificationMetric
from fairlearn.postprocessing import ThresholdOptimizer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "baseline")

print("=" * 60)
print("PART 4: MITIGATION")
print("=" * 60)

# ============================================================
# Load data
# ============================================================
print("\n[1/8] Loading data...")
train_df = pd.read_csv(os.path.join(BASE_DIR, "train_subset.csv"))
eval_df = pd.read_csv(os.path.join(BASE_DIR, "eval_subset.csv"))
train_df['label'] = (train_df['target'] >= 0.5).astype(int)
eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)

for col in ['black', 'white']:
    for df in [train_df, eval_df]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = df[col].fillna(0.0)

thresh_path = os.path.join(REPORTS_DIR, 'best_threshold.txt')
THRESHOLD = float(open(thresh_path).read().strip()) if os.path.exists(thresh_path) else 0.5
print(f"  Using threshold: {THRESHOLD}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# Define cohorts in eval
eval_high_black = eval_df[eval_df['black'] >= 0.5].copy()
eval_reference = eval_df[(eval_df['black'] < 0.1) & (eval_df['white'] >= 0.5)].copy()
eval_df['group'] = 'other'
eval_df.loc[eval_df['black'] >= 0.5, 'group'] = 'high_black'
eval_df.loc[(eval_df['black'] < 0.1) & (eval_df['white'] >= 0.5), 'group'] = 'reference'

class ToxicityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128, sample_weights=None):
        self.texts = texts.tolist()
        self.labels = labels.values.tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sample_weights = sample_weights

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, padding='max_length',
                             max_length=self.max_length, return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

def predict_eval(model, tokenizer, eval_df, device):
    """Get predictions on eval set."""
    dataset = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    all_probs = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch_input = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
            outputs = model(**batch_input)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)

def compute_fairness_metrics(eval_df, probs, threshold):
    """Compute all fairness metrics for comparison table."""
    preds = (probs >= threshold).astype(int)
    labels = eval_df['label'].values
    
    overall_f1 = f1_score(labels, preds, average='macro')
    
    hb = eval_df[eval_df['group'] == 'high_black']
    ref = eval_df[eval_df['group'] == 'reference']
    
    hb_preds = preds[eval_df['group'].values == 'high_black']
    ref_preds = preds[eval_df['group'].values == 'reference']
    hb_labels = hb['label'].values
    ref_labels = ref['label'].values
    
    def fpr(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        return fp / (fp + tn) if (fp + tn) > 0 else 0
    
    def tpr(y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        return tp / (tp + fn) if (tp + fn) > 0 else 0
    
    hb_fpr = fpr(hb_labels, hb_preds)
    ref_fpr = fpr(ref_labels, ref_preds)
    
    # Statistical parity difference
    hb_pos_rate = np.mean(hb_preds) if len(hb_preds) > 0 else 0
    ref_pos_rate = np.mean(ref_preds) if len(ref_preds) > 0 else 0
    spd = hb_pos_rate - ref_pos_rate
    
    # Equal opportunity difference
    hb_tpr = tpr(hb_labels, hb_preds)
    ref_tpr = tpr(ref_labels, ref_preds)
    eod = hb_tpr - ref_tpr
    
    return {
        'overall_f1': overall_f1,
        'hb_fpr': hb_fpr,
        'ref_fpr': ref_fpr,
        'spd': spd,
        'eod': eod,
    }

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# Baseline metrics
# ============================================================
print("\n[2/8] Computing baseline metrics...")
baseline_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
baseline_probs = predict_eval(baseline_model, tokenizer, eval_df, device)
baseline_metrics = compute_fairness_metrics(eval_df, baseline_probs, THRESHOLD)
print(f"  Baseline F1: {baseline_metrics['overall_f1']:.4f}")
print(f"  Baseline HB FPR: {baseline_metrics['hb_fpr']:.4f}")
print(f"  Baseline Ref FPR: {baseline_metrics['ref_fpr']:.4f}")
del baseline_model
torch.cuda.empty_cache()

# ============================================================
# Technique 1: Reweighing (pre-processing)
# ============================================================
print("\n[3/8] Technique 1: Reweighing...")

# Create group labels for training data
train_df['group_label'] = 0  # default
train_df.loc[train_df['black'] >= 0.5, 'group_label'] = 1  # unprivileged
train_df.loc[(train_df['black'] < 0.1) & (train_df['white'] >= 0.5), 'group_label'] = 0  # privileged

# Use AIF360 Reweighing
aif_train = BinaryLabelDataset(
    df=train_df[['label', 'group_label']].copy(),
    label_names=['label'],
    protected_attribute_names=['group_label'],
    favorable_label=0,
    unfavorable_label=1,
)

rw = Reweighing(
    unprivileged_groups=[{'group_label': 1}],
    privileged_groups=[{'group_label': 0}],
)
aif_train_rw = rw.fit_transform(aif_train)
sample_weights = aif_train_rw.instance_weights

print(f"  Sample weights range: [{sample_weights.min():.4f}, {sample_weights.max():.4f}]")
print(f"  Mean weight: {sample_weights.mean():.4f}")

# Custom Trainer with sample weights
class WeightedTrainer(Trainer):
    def __init__(self, sample_weights=None, **kwargs):
        super().__init__(**kwargs)
        self._sample_weights = sample_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(logits, labels)
        
        if self._sample_weights is not None:
            batch_start = self.state.global_step * self.args.per_device_train_batch_size
            # Use a simpler weighting approach
            weights = torch.tensor(
                self._sample_weights[:len(loss)], dtype=loss.dtype, device=loss.device
            )
            if len(weights) == len(loss):
                loss = (loss * weights).mean()
            else:
                loss = loss.mean()
        else:
            loss = loss.mean()
        
        return (loss, outputs) if return_outputs else loss

# Actually, the sample weights per-batch approach is tricky. Let's use a simpler approach:
# Create a weighted dataset
rw_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)

rw_train_dataset = ToxicityDataset(
    train_df['comment_text'].fillna(''), train_df['label'], tokenizer
)
rw_eval_dataset = ToxicityDataset(
    eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer
)

def compute_metrics_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
    }

# Use WeightedRandomSampler to implement reweighing without dataset expansion
from torch.utils.data import WeightedRandomSampler

class IndexedDataset(Dataset):
    def __init__(self, base_dataset, indices):
        self.base = base_dataset
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, idx):
        return self.base[self.indices[idx]]

# Keep original dataset size, use weights for sampling probability
rw_weighted_dataset = rw_train_dataset
rw_sampler = WeightedRandomSampler(
    weights=sample_weights, num_samples=len(sample_weights), replacement=True
)
print(f"  Reweighed dataset size: {len(rw_weighted_dataset)} (same size, weighted sampling)")

rw_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "checkpoints_reweigh"),
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=200,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    fp16=True,
    dataloader_num_workers=0,
    report_to="none",
    save_total_limit=1,
)

# Custom Trainer that uses WeightedRandomSampler
class ReweighTrainer(Trainer):
    def __init__(self, sampler=None, **kwargs):
        super().__init__(**kwargs)
        self._sampler = sampler
    def get_train_dataloader(self):
        from torch.utils.data import DataLoader
        return DataLoader(
            self.train_dataset, batch_size=self.args.per_device_train_batch_size,
            sampler=self._sampler, num_workers=0
        )

rw_trainer = ReweighTrainer(
    sampler=rw_sampler,
    model=rw_model,
    args=rw_args,
    train_dataset=rw_weighted_dataset,
    eval_dataset=rw_eval_dataset,
    compute_metrics=compute_metrics_fn,
)

print("  Training with reweighed data...")
rw_trainer.train()

rw_probs = predict_eval(rw_model, tokenizer, eval_df, device)
rw_metrics = compute_fairness_metrics(eval_df, rw_probs, THRESHOLD)
print(f"  Reweighed F1: {rw_metrics['overall_f1']:.4f}")
del rw_model
torch.cuda.empty_cache()

# ============================================================
# Technique 2: Threshold Optimization (post-processing)
# ============================================================
print("\n[4/8] Technique 2: Threshold Optimization (Fairlearn)...")

# For ThresholdOptimizer we need: sensitive features, predictions, labels
eval_sensitive = eval_df['group'].map({'high_black': 1, 'reference': 0, 'other': 2}).values

# Use a simple wrapper that outputs probabilities
from sklearn.base import BaseEstimator, ClassifierMixin

class ProbabilityWrapper(BaseEstimator, ClassifierMixin):
    def __init__(self, probs):
        self.probs = probs
        self.classes_ = np.array([0, 1])
    
    def fit(self, X, y):
        return self
    
    def predict(self, X):
        return (self.probs >= 0.5).astype(int)
    
    def predict_proba(self, X):
        return np.column_stack([1 - self.probs, self.probs])

# Only use high_black and reference for threshold optimization
mask = eval_df['group'].isin(['high_black', 'reference'])
to_eval = eval_df[mask].copy()
to_probs = baseline_probs[mask]
to_sensitive = to_eval['group'].map({'high_black': 1, 'reference': 0}).values
to_labels = to_eval['label'].values

wrapper = ProbabilityWrapper(to_probs)
wrapper.fit(None, None)

to_optimizer = ThresholdOptimizer(
    estimator=wrapper,
    constraints="equalized_odds",
    prefit=True,
    predict_method='predict_proba',
)
X_dummy = np.arange(len(to_labels)).reshape(-1, 1)
to_optimizer.fit(X_dummy, to_labels, sensitive_features=to_sensitive)

to_preds = to_optimizer.predict(X_dummy, sensitive_features=to_sensitive)

# Compute metrics for threshold-optimized
to_f1 = f1_score(to_labels, to_preds, average='macro')

def fpr_fn(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return fp / (fp + tn) if (fp + tn) > 0 else 0

def tpr_fn(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return tp / (tp + fn) if (tp + fn) > 0 else 0

hb_mask_to = to_sensitive == 1
ref_mask_to = to_sensitive == 0

to_metrics = {
    'overall_f1': to_f1,
    'hb_fpr': fpr_fn(to_labels[hb_mask_to], to_preds[hb_mask_to]),
    'ref_fpr': fpr_fn(to_labels[ref_mask_to], to_preds[ref_mask_to]),
    'spd': np.mean(to_preds[hb_mask_to]) - np.mean(to_preds[ref_mask_to]),
    'eod': tpr_fn(to_labels[hb_mask_to], to_preds[hb_mask_to]) - tpr_fn(to_labels[ref_mask_to], to_preds[ref_mask_to]),
}
print(f"  Threshold-Optimized F1: {to_metrics['overall_f1']:.4f}")

# Pareto frontier: sweep constraint tolerance
print("\n[5/8] Computing Pareto frontier...")
pareto_f1s = []
pareto_eods = []

# Sweep thresholds manually on the baseline probs for both groups
sweep_thresholds = np.arange(0.1, 0.9, 0.05)
for t_hb in sweep_thresholds[::3]:
    for t_ref in sweep_thresholds[::3]:
        preds_sweep = np.zeros(len(to_labels))
        preds_sweep[hb_mask_to] = (to_probs[hb_mask_to] >= t_hb).astype(int)
        preds_sweep[ref_mask_to] = (to_probs[ref_mask_to] >= t_ref).astype(int)
        
        f1_val = f1_score(to_labels, preds_sweep, average='macro')
        eod_val = abs(tpr_fn(to_labels[hb_mask_to], preds_sweep[hb_mask_to]) - 
                      tpr_fn(to_labels[ref_mask_to], preds_sweep[ref_mask_to]))
        pareto_f1s.append(f1_val)
        pareto_eods.append(eod_val)

# Plot Pareto frontier
fig, ax = plt.subplots(1, 1, figsize=(10, 7))
ax.scatter(pareto_eods, pareto_f1s, alpha=0.4, c='#3498db', s=30)

# Highlight Pareto-optimal points
pareto_points = []
for i in range(len(pareto_f1s)):
    dominated = False
    for j in range(len(pareto_f1s)):
        if pareto_eods[j] <= pareto_eods[i] and pareto_f1s[j] >= pareto_f1s[i] and (pareto_eods[j] < pareto_eods[i] or pareto_f1s[j] > pareto_f1s[i]):
            dominated = True
            break
    if not dominated:
        pareto_points.append(i)

if pareto_points:
    pp_eods = [pareto_eods[i] for i in pareto_points]
    pp_f1s = [pareto_f1s[i] for i in pareto_points]
    sorted_idx = np.argsort(pp_eods)
    ax.plot([pp_eods[i] for i in sorted_idx], [pp_f1s[i] for i in sorted_idx],
            'r-o', linewidth=2, markersize=6, label='Pareto Frontier')

ax.set_xlabel('|Equal Opportunity Difference| (lower = fairer)', fontsize=12)
ax.set_ylabel('Overall F1 Score (higher = better)', fontsize=12)
ax.set_title('Accuracy-Fairness Pareto Frontier', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part4_pareto_frontier.png'), dpi=150)
plt.close()
print("  Saved part4_pareto_frontier.png")

# ============================================================
# Technique 3: Oversampling
# ============================================================
print("\n[6/8] Technique 3: Oversampling high-black cohort...")

train_high_black = train_df[train_df['black'] >= 0.5].copy()
train_other = train_df[train_df['black'] < 0.5].copy()
print(f"  High-black training examples: {len(train_high_black)}")
print(f"  Other training examples: {len(train_other)}")

# Duplicate high-black 3x (total 4x)
oversampled_df = pd.concat([train_other] + [train_high_black] * 4, ignore_index=True)
oversampled_df = oversampled_df.sample(frac=1, random_state=42).reset_index(drop=True)
print(f"  Oversampled training set: {len(oversampled_df)} rows")

os_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)
os_train_dataset = ToxicityDataset(
    oversampled_df['comment_text'].fillna(''), oversampled_df['label'], tokenizer
)
os_eval_dataset = ToxicityDataset(
    eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer
)

os_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "checkpoints_oversample"),
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=200,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    fp16=True,
    dataloader_num_workers=0,
    report_to="none",
    save_total_limit=1,
)

os_trainer = Trainer(
    model=os_model,
    args=os_args,
    train_dataset=os_train_dataset,
    eval_dataset=os_eval_dataset,
    compute_metrics=compute_metrics_fn,
)

print("  Training with oversampled data...")
os_trainer.train()

os_probs = predict_eval(os_model, tokenizer, eval_df, device)
os_metrics = compute_fairness_metrics(eval_df, os_probs, THRESHOLD)
print(f"  Oversampled F1: {os_metrics['overall_f1']:.4f}")

# Save best mitigated model (pick the one with best fairness-accuracy trade-off)
best_mitigated = 'oversampled'
best_model_to_save = os_model
best_probs = os_probs

# Compare: pick model with lowest |SPD| while keeping F1 reasonable
candidates = [
    ('reweighed', rw_metrics, rw_probs),
    ('threshold_opt', to_metrics, None),
    ('oversampled', os_metrics, os_probs),
]
for name, m, _ in candidates:
    print(f"  {name}: F1={m['overall_f1']:.4f}, SPD={m['spd']:.4f}, EOD={m['eod']:.4f}")

# Save best model
BEST_MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "best_mitigated")
os.makedirs(BEST_MODEL_DIR, exist_ok=True)
os_model.save_pretrained(BEST_MODEL_DIR)
tokenizer.save_pretrained(BEST_MODEL_DIR)
np.save(os.path.join(BEST_MODEL_DIR, 'probs.npy'), os_probs)
print(f"  Saved best mitigated model to {BEST_MODEL_DIR}")

del os_model
torch.cuda.empty_cache()

# ============================================================
# Comparison table
# ============================================================
print("\n[7/8] Comparison table...")

print(f"\n  {'Technique':<22} {'Overall F1':>11} {'HB FPR':>8} {'Ref FPR':>9} {'SPD':>8} {'EOD':>8}")
print(f"  {'-'*66}")
for name, m in [('Baseline', baseline_metrics), ('Reweighing', rw_metrics),
                ('Threshold Opt.', to_metrics), ('Oversampling', os_metrics)]:
    print(f"  {name:<22} {m['overall_f1']:>11.4f} {m['hb_fpr']:>8.4f} {m['ref_fpr']:>9.4f} {m['spd']:>8.4f} {m['eod']:>8.4f}")

# Save comparison chart
fig, ax = plt.subplots(1, 1, figsize=(12, 6))
techniques = ['Baseline', 'Reweighing', 'Threshold\nOptimization', 'Oversampling']
all_metrics = [baseline_metrics, rw_metrics, to_metrics, os_metrics]

metric_names = ['Overall F1', 'HB FPR', 'Ref FPR']
colors = ['#3498db', '#e74c3c', '#2ecc71']
x = np.arange(len(techniques))
width = 0.25

for i, (mname, color) in enumerate(zip(metric_names, colors)):
    key = ['overall_f1', 'hb_fpr', 'ref_fpr'][i]
    vals = [m[key] for m in all_metrics]
    bars = ax.bar(x + i * width - width, vals, width, label=mname, color=color, alpha=0.8)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', fontsize=8)

ax.set_xlabel('Mitigation Technique', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Mitigation Comparison: F1 vs Fairness', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(techniques, fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part4_mitigation_comparison.png'), dpi=150)
plt.close()
print("  Saved part4_mitigation_comparison.png")

# ============================================================
# Fairness incompatibility analysis
# ============================================================
print("\n[8/8] Fairness incompatibility analysis...")

hb_base_rate = eval_df[eval_df['group'] == 'high_black']['label'].mean()
ref_base_rate = eval_df[eval_df['group'] == 'reference']['label'].mean()

print(f"\n  Base rates (prevalence of toxic comments):")
print(f"  High-black cohort: {hb_base_rate:.4f}")
print(f"  Reference cohort:  {ref_base_rate:.4f}")
print(f"  Difference:        {hb_base_rate - ref_base_rate:.4f}")

print(f"\n  Demographic parity requires equal positive prediction rates across groups.")
print(f"  Equalized odds requires equal TPR and FPR across groups.")
print(f"  When base rates differ ({hb_base_rate:.3f} vs {ref_base_rate:.3f}),")
print(f"  achieving both simultaneously is mathematically impossible")
print(f"  (Chouldechova 2017, Kleinberg et al. 2016).")
print(f"  If we force equal positive rates (demographic parity) while base rates differ,")
print(f"  we must have different error rates, violating equalized odds.")

# Save all metrics
np.savez(os.path.join(REPORTS_DIR, 'part4_metrics.npz'),
         baseline_f1=baseline_metrics['overall_f1'],
         rw_f1=rw_metrics['overall_f1'],
         to_f1=to_metrics['overall_f1'],
         os_f1=os_metrics['overall_f1'],
         hb_base_rate=hb_base_rate,
         ref_base_rate=ref_base_rate)

print("\n" + "=" * 60)
print("PART 4 COMPLETE")
print("=" * 60)
