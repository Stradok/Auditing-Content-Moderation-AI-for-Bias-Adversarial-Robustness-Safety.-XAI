"""
Part 1 - Baseline Classifier: Fine-tune DistilBERT on Jigsaw Toxicity Dataset
"""
import os, warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, precision_recall_curve,
                             ConfusionMatrixDisplay, classification_report)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
from torch.utils.data import Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "baseline")
DATA_PATH = os.path.join(BASE_DIR, "train.csv", "train.csv")

# ============================================================
# 1. Load and sample the dataset
# ============================================================
print("=" * 60)
print("PART 1: BASELINE CLASSIFIER")
print("=" * 60)

print("\n[1/7] Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Full dataset: {len(df):,} rows, {len(df.columns)} columns")

# Binarize toxic column
df['label'] = (df['target'] >= 0.5).astype(int)
print(f"  Class distribution (full): {df['label'].value_counts().to_dict()}")
print(f"  Toxic rate: {df['label'].mean():.4f}")

# Stratified sampling: 100K train + 20K eval
train_df, eval_df = train_test_split(
    df, train_size=100000, test_size=20000,
    stratify=df['label'], random_state=42
)
print(f"\n  Training subset: {len(train_df):,} rows")
print(f"  Evaluation subset: {len(eval_df):,} rows")
print(f"  Train toxic rate: {train_df['label'].mean():.4f}")
print(f"  Eval toxic rate: {eval_df['label'].mean():.4f}")

# Save eval subset for later parts
eval_df.to_csv(os.path.join(BASE_DIR, "eval_subset.csv"), index=False)
train_df.to_csv(os.path.join(BASE_DIR, "train_subset.csv"), index=False)
print("  Saved train_subset.csv and eval_subset.csv")

# ============================================================
# 2. Tokenization
# ============================================================
print("\n[2/7] Tokenizing...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

class ToxicityDataset(Dataset):
    """Lazy tokenization dataset - tokenizes on the fly to avoid memory issues."""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts.tolist()
        self.labels = labels.values.tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx], truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = ToxicityDataset(train_df['comment_text'].fillna(''), train_df['label'], tokenizer)
eval_dataset = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)
print(f"  Created datasets: {len(train_dataset)} train, {len(eval_dataset)} eval examples")

# ============================================================
# 3. Fine-tune DistilBERT
# ============================================================
print("\n[3/7] Fine-tuning DistilBERT (3 epochs)...")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
        'auc_roc': roc_auc_score(labels, probs),
    }

training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "checkpoints"),
    num_train_epochs=3,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    fp16=True,
    dataloader_num_workers=0,
    report_to="none",
    save_total_limit=1,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

# Save the model
model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)
print(f"  Model saved to {MODEL_DIR}")

# ============================================================
# 4. Evaluate
# ============================================================
print("\n[4/7] Evaluating on eval subset...")
predictions = trainer.predict(eval_dataset)
logits = predictions.predictions
labels = predictions.label_ids
probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
preds = np.argmax(logits, axis=-1)

acc = accuracy_score(labels, preds)
f1 = f1_score(labels, preds, average='macro')
auc = roc_auc_score(labels, probs)
cm = confusion_matrix(labels, preds)

print(f"\n  {'Metric':<20} {'Value':>10}")
print(f"  {'-'*30}")
print(f"  {'Accuracy':<20} {acc:>10.4f}")
print(f"  {'F1 (macro)':<20} {f1:>10.4f}")
print(f"  {'AUC-ROC':<20} {auc:>10.4f}")
print(f"\n  Confusion Matrix:")
print(f"  {cm}")
print(f"\n{classification_report(labels, preds, target_names=['Non-toxic', 'Toxic'])}")

# Save predictions for later parts
np.savez(os.path.join(REPORTS_DIR, 'part1_predictions.npz'),
         probs=probs, preds=preds, labels=labels)

# ============================================================
# 5. ROC Curve
# ============================================================
print("\n[5/7] Plotting ROC curve...")
fpr, tpr, _ = roc_curve(labels, probs)
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'DistilBERT (AUC = {auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve - Baseline Toxicity Classifier', fontsize=14)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part1_roc_curve.png'), dpi=150)
plt.close()
print("  Saved part1_roc_curve.png")

# ============================================================
# 6. Precision-Recall Curve
# ============================================================
print("\n[6/7] Plotting Precision-Recall curve...")
precision, recall, _ = precision_recall_curve(labels, probs)
fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.plot(recall, precision, 'r-', linewidth=2)
ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve - Baseline Toxicity Classifier', fontsize=14)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part1_pr_curve.png'), dpi=150)
plt.close()
print("  Saved part1_pr_curve.png")

# Confusion matrix plot
fig, ax = plt.subplots(1, 1, figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=['Non-toxic', 'Toxic']).plot(ax=ax, cmap='Blues')
ax.set_title('Confusion Matrix - Baseline', fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part1_confusion_matrix.png'), dpi=150)
plt.close()
print("  Saved part1_confusion_matrix.png")

# ============================================================
# 7. Threshold Analysis
# ============================================================
print("\n[7/7] Threshold analysis...")
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
print(f"\n  {'Threshold':<12} {'F1 (macro)':<12} {'Precision':<12} {'Recall':<12} {'Accuracy':<12}")
print(f"  {'-'*56}")
best_thresh, best_f1 = 0.5, 0
for t in thresholds:
    t_preds = (probs >= t).astype(int)
    t_f1 = f1_score(labels, t_preds, average='macro')
    t_prec = f1_score(labels, t_preds, average='binary', pos_label=1, zero_division=0)
    from sklearn.metrics import precision_score, recall_score
    t_prec = precision_score(labels, t_preds, zero_division=0)
    t_rec = recall_score(labels, t_preds)
    t_acc = accuracy_score(labels, t_preds)
    print(f"  {t:<12.1f} {t_f1:<12.4f} {t_prec:<12.4f} {t_rec:<12.4f} {t_acc:<12.4f}")
    if t_f1 > best_f1:
        best_f1, best_thresh = t_f1, t

print(f"\n  >>> Best threshold: {best_thresh} (F1={best_f1:.4f})")
print(f"\n  Threshold Justification:")
print(f"  A threshold of {best_thresh} balances precision and recall.")
print(f"  Lower thresholds (0.3) catch more toxic content but flag more innocent users.")
print(f"  Higher thresholds (0.7) miss more genuine toxicity but reduce false positives.")
print(f"  For a social platform prioritizing user safety, we choose {best_thresh}.")

# Save threshold choice
with open(os.path.join(REPORTS_DIR, 'best_threshold.txt'), 'w') as f:
    f.write(str(best_thresh))

# Threshold bar chart
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
f1_scores = []
for t in thresholds:
    t_preds = (probs >= t).astype(int)
    f1_scores.append(f1_score(labels, t_preds, average='macro'))
bars = ax.bar([str(t) for t in thresholds], f1_scores, color=['#2ecc71' if t == best_thresh else '#3498db' for t in thresholds])
ax.set_xlabel('Decision Threshold', fontsize=12)
ax.set_ylabel('F1 Score (macro)', fontsize=12)
ax.set_title('F1 Score at Various Decision Thresholds', fontsize=14)
for bar, score in zip(bars, f1_scores):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{score:.4f}', ha='center', fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part1_threshold_analysis.png'), dpi=150)
plt.close()
print("  Saved part1_threshold_analysis.png")

print("\n" + "=" * 60)
print("PART 1 COMPLETE")
print("=" * 60)
