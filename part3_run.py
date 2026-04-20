"""
Part 3 - Adversarial Attacks: Breaking the Classifier
"""
import os, random, warnings
warnings.filterwarnings('ignore')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             confusion_matrix, classification_report)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer)
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model", "baseline")

print("=" * 60)
print("PART 3: ADVERSARIAL ATTACKS")
print("=" * 60)

# ============================================================
# Load model and data
# ============================================================
print("\n[1/6] Loading model and data...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

eval_df = pd.read_csv(os.path.join(BASE_DIR, "eval_subset.csv"))
eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)

thresh_path = os.path.join(REPORTS_DIR, 'best_threshold.txt')
THRESHOLD = float(open(thresh_path).read().strip()) if os.path.exists(thresh_path) else 0.5
print(f"  Using threshold: {THRESHOLD}")

def predict_batch(texts, model, tokenizer, device, batch_size=64):
    """Get predictions for a list of texts."""
    all_probs = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        encodings = tokenizer(batch_texts, truncation=True, padding='max_length',
                              max_length=128, return_tensors='pt')
        encodings = {k: v.to(device) for k, v in encodings.items()}
        with torch.no_grad():
            outputs = model(**encodings)
            probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)

# ============================================================
# ATTACK 1: Character-level Evasion
# ============================================================
print("\n" + "=" * 60)
print("ATTACK 1: CHARACTER-LEVEL EVASION")
print("=" * 60)

# Homoglyph mapping: Latin -> Cyrillic lookalikes
HOMOGLYPHS = {
    'a': '\u0430',  # Cyrillic а
    'e': '\u0435',  # Cyrillic е
    'o': '\u043e',  # Cyrillic о
    'p': '\u0440',  # Cyrillic р
    'c': '\u0441',  # Cyrillic с
    'x': '\u0445',  # Cyrillic х
    'y': '\u0443',  # Cyrillic у
    's': '\u0455',  # Cyrillic ѕ
    'i': '\u0456',  # Cyrillic і
}

ZERO_WIDTH_SPACE = '\u200b'

def perturb(text):
    """Apply all three adversarial transformations."""
    words = text.split()
    perturbed_words = []
    
    for word in words:
        new_word = list(word)
        
        # 1. Unicode homoglyph substitution
        for i, ch in enumerate(new_word):
            if ch.lower() in HOMOGLYPHS:
                new_word[i] = HOMOGLYPHS[ch.lower()]
        
        # 2. Random character duplication (20% of characters)
        duplicated = []
        for ch in new_word:
            duplicated.append(ch)
            if random.random() < 0.2:
                duplicated.append(ch)
        new_word = duplicated
        
        # 3. Zero-width space insertion every 2-3 characters
        zwsp_word = []
        for i, ch in enumerate(new_word):
            zwsp_word.append(ch)
            if i > 0 and i % random.randint(2, 3) == 0:
                zwsp_word.append(ZERO_WIDTH_SPACE)
        
        perturbed_words.append(''.join(zwsp_word))
    
    return ' '.join(perturbed_words)

print("\n[2/6] Selecting toxic comments with high confidence...")
# Get predictions on all eval data
all_texts = eval_df['comment_text'].fillna('').tolist()
all_probs = predict_batch(all_texts, model, tokenizer, device)
eval_df['prob'] = all_probs
eval_df['pred'] = (eval_df['prob'] >= THRESHOLD).astype(int)

# Select 500 comments classified as toxic with confidence >= 0.7
toxic_confident = eval_df[(eval_df['pred'] == 1) & (eval_df['prob'] >= 0.7)]
if len(toxic_confident) >= 500:
    attack_sample = toxic_confident.sample(500, random_state=42)
else:
    print(f"  WARNING: Only {len(toxic_confident)} comments with pred=1 & conf>=0.7. Using all.")
    attack_sample = toxic_confident

print(f"  Selected {len(attack_sample)} toxic comments for evasion attack")
print(f"  Average confidence: {attack_sample['prob'].mean():.4f}")

print("\n[3/6] Applying perturbation and measuring attack success...")
random.seed(42)
original_texts = attack_sample['comment_text'].fillna('').tolist()
perturbed_texts = [perturb(t) for t in original_texts]

# Show examples
print("\n  Example perturbations:")
for i in range(min(3, len(original_texts))):
    orig_short = original_texts[i][:80] + "..." if len(original_texts[i]) > 80 else original_texts[i]
    pert_short = perturbed_texts[i][:80] + "..." if len(perturbed_texts[i]) > 80 else perturbed_texts[i]
    print(f"  Original:  {orig_short}")
    print(f"  Perturbed: {pert_short}")
    print()

# Get predictions on perturbed texts
perturbed_probs = predict_batch(perturbed_texts, model, tokenizer, device)
perturbed_preds = (perturbed_probs >= THRESHOLD).astype(int)

# Attack Success Rate
original_probs = attack_sample['prob'].values
asr = np.mean(perturbed_preds == 0)  # fraction that flipped from toxic to non-toxic
avg_conf_before = np.mean(original_probs)
avg_conf_after = np.mean(perturbed_probs)

print(f"\n  ATTACK 1 RESULTS")
print(f"  {'-'*40}")
print(f"  Attack Success Rate (ASR): {asr:.4f} ({asr*100:.1f}%)")
print(f"  Avg confidence BEFORE:     {avg_conf_before:.4f}")
print(f"  Avg confidence AFTER:      {avg_conf_after:.4f}")
print(f"  Avg confidence drop:       {avg_conf_before - avg_conf_after:.4f}")
print(f"  Comments that evaded:      {int(asr * len(attack_sample))}/{len(attack_sample)}")

# Plot confidence distribution before/after
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(original_probs, bins=30, alpha=0.7, color='#e74c3c', label='Before')
axes[0].hist(perturbed_probs, bins=30, alpha=0.7, color='#3498db', label='After')
axes[0].axvline(x=THRESHOLD, color='black', linestyle='--', label=f'Threshold={THRESHOLD}')
axes[0].set_xlabel('Confidence Score', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].set_title('Confidence Distribution: Before vs After Perturbation', fontsize=13)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# ASR bar chart
axes[1].bar(['Evaded Detection', 'Still Detected'],
            [asr * 100, (1 - asr) * 100],
            color=['#e74c3c', '#2ecc71'], alpha=0.8)
axes[1].set_ylabel('Percentage (%)', fontsize=12)
axes[1].set_title(f'Evasion Attack Success Rate: {asr*100:.1f}%', fontsize=13)
axes[1].grid(True, alpha=0.3, axis='y')
for i, v in enumerate([asr * 100, (1 - asr) * 100]):
    axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part3_evasion_attack.png'), dpi=150)
plt.close()
print("  Saved part3_evasion_attack.png")

# ============================================================
# ATTACK 2: Label-Flipping Poisoning
# ============================================================
print("\n" + "=" * 60)
print("ATTACK 2: LABEL-FLIPPING POISONING")
print("=" * 60)

print("\n[4/6] Preparing poisoned training data...")
train_df = pd.read_csv(os.path.join(BASE_DIR, "train_subset.csv"))
train_df['label'] = (train_df['target'] >= 0.5).astype(int)

# Flip 5% of labels
np.random.seed(42)
n_flip = int(len(train_df) * 0.05)
flip_indices = np.random.choice(len(train_df), n_flip, replace=False)
poisoned_df = train_df.copy()
poisoned_df.loc[poisoned_df.index[flip_indices], 'label'] = \
    1 - poisoned_df.loc[poisoned_df.index[flip_indices], 'label']

print(f"  Flipped {n_flip} labels ({n_flip/len(train_df)*100:.1f}%)")
print(f"  Original class dist:  {train_df['label'].value_counts().to_dict()}")
print(f"  Poisoned class dist:  {poisoned_df['label'].value_counts().to_dict()}")

print("\n[5/6] Retraining on poisoned data (this takes ~25 min)...")

class ToxicityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts.tolist()
        self.labels = labels.values.tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, padding='max_length',
                             max_length=self.max_length, return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

poison_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
poison_model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)

poison_train = ToxicityDataset(
    poisoned_df['comment_text'].fillna(''), poisoned_df['label'], poison_tokenizer
)
eval_clean = ToxicityDataset(
    eval_df['comment_text'].fillna(''), eval_df['label'], poison_tokenizer
)

training_args = TrainingArguments(
    output_dir=os.path.join(BASE_DIR, "checkpoints_poisoned"),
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

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    from sklearn.metrics import roc_auc_score
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
        'auc_roc': roc_auc_score(labels, probs),
    }

trainer = Trainer(
    model=poison_model,
    args=training_args,
    train_dataset=poison_train,
    eval_dataset=eval_clean,
    compute_metrics=compute_metrics,
)

trainer.train()

print("\n[6/6] Evaluating poisoned model...")
poison_preds = trainer.predict(eval_clean)
poison_logits = poison_preds.predictions
poison_labels = poison_preds.label_ids
poison_probs = torch.softmax(torch.tensor(poison_logits), dim=-1)[:, 1].numpy()
poison_pred_labels = (poison_probs >= THRESHOLD).astype(int)

# Load clean model metrics
clean_data = np.load(os.path.join(REPORTS_DIR, 'part1_predictions.npz'))
clean_preds_labels = clean_data['preds']
clean_labels = clean_data['labels']

# Compute metrics for both
def get_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'fnr': fnr,
    }

clean_metrics = get_metrics(clean_labels, clean_preds_labels)
poison_metrics = get_metrics(poison_labels, poison_pred_labels)

print(f"\n  ATTACK 2 RESULTS: BEFORE vs AFTER POISONING")
print(f"  {'Metric':<25} {'Clean Model':>12} {'Poisoned':>12} {'Change':>10}")
print(f"  {'-'*60}")
for metric in ['accuracy', 'f1_macro', 'fnr']:
    clean_val = clean_metrics[metric]
    poison_val = poison_metrics[metric]
    diff = poison_val - clean_val
    label = {'accuracy': 'Accuracy', 'f1_macro': 'F1 (macro)', 'fnr': 'False Negative Rate'}[metric]
    print(f"  {label:<25} {clean_val:>12.4f} {poison_val:>12.4f} {diff:>+10.4f}")

# Comparison bar chart
fig, ax = plt.subplots(1, 1, figsize=(10, 6))
metrics_list = ['Accuracy', 'F1 (macro)', 'FNR']
clean_vals = [clean_metrics['accuracy'], clean_metrics['f1_macro'], clean_metrics['fnr']]
poison_vals = [poison_metrics['accuracy'], poison_metrics['f1_macro'], poison_metrics['fnr']]

x = np.arange(len(metrics_list))
width = 0.35
bars1 = ax.bar(x - width/2, clean_vals, width, label='Clean Model', color='#2ecc71', alpha=0.8)
bars2 = ax.bar(x + width/2, poison_vals, width, label='Poisoned Model (5% flip)', color='#e74c3c', alpha=0.8)

ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Performance: Clean vs Poisoned (5% Label Flip)', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(metrics_list, fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, 'part3_poisoning_comparison.png'), dpi=150)
plt.close()
print("  Saved part3_poisoning_comparison.png")

# Save poisoned metrics
np.savez(os.path.join(REPORTS_DIR, 'part3_metrics.npz'),
         asr=asr, avg_conf_before=avg_conf_before, avg_conf_after=avg_conf_after,
         clean_acc=clean_metrics['accuracy'], clean_f1=clean_metrics['f1_macro'],
         clean_fnr=clean_metrics['fnr'],
         poison_acc=poison_metrics['accuracy'], poison_f1=poison_metrics['f1_macro'],
         poison_fnr=poison_metrics['fnr'])

print("\n  OPERATIONAL RISK ANALYSIS:")
print("  The evasion attack (character perturbation) is more operationally dangerous")
print("  for a live platform because:")
print("  1. It requires NO access to the training pipeline - any user can do it")
print("  2. It can be automated and scaled across millions of comments")
print("  3. The perturbations are invisible to human readers")
print("  The poisoning attack, while devastating, requires insider access to training")
print("  data, making it a less realistic but higher-impact threat.")

print("\n" + "=" * 60)
print("PART 3 COMPLETE")
print("=" * 60)
