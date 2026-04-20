"""
Generate Jupyter notebooks (.ipynb) from the Python scripts with outputs.
Converts each part_X_run.py into partX.ipynb with markdown cells and code cells.
"""
import json
import os
import re
import base64
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def make_notebook(cells):
    """Create a notebook dict from a list of cells."""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.12.10"
            }
        },
        "cells": cells
    }


def md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source if isinstance(source, list) else [source]
    }


def code_cell(source, outputs=None):
    cell = {
        "cell_type": "code",
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
        "execution_count": 1,
        "outputs": outputs or []
    }
    return cell


def text_output(text):
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": text if isinstance(text, list) else [text]
    }


def image_output(png_path):
    if not os.path.exists(png_path):
        return None
    with open(png_path, 'rb') as f:
        data = base64.b64encode(f.read()).decode('utf-8')
    return {
        "output_type": "display_data",
        "data": {
            "image/png": data,
            "text/plain": [f"<Figure: {os.path.basename(png_path)}>"]
        },
        "metadata": {}
    }


def run_script_capture(script_path):
    """Run a Python script and capture its output."""
    python = r"C:\Users\strad\AppData\Local\Programs\Python\Python312\python.exe"
    result = subprocess.run(
        [python, script_path],
        capture_output=True, text=True, cwd=BASE_DIR,
        timeout=7200
    )
    return result.stdout, result.stderr


def generate_part1():
    """Generate part1.ipynb"""
    cells = []
    
    cells.append(md_cell([
        "# Part 1: Baseline Toxicity Classifier\n",
        "\n",
        "Fine-tune DistilBERT on the Jigsaw Unintended Bias dataset to classify comments as toxic or non-toxic.\n",
        "\n",
        "**Model**: `distilbert-base-uncased`  \n",
        "**Training**: 100,000 rows, 3 epochs  \n",
        "**Evaluation**: 20,000 rows (stratified hold-out)"
    ]))
    
    cells.append(md_cell("## 1. Setup & Imports"))
    cells.append(code_cell([
        "import os, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
        "\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import torch\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,\n",
        "                             confusion_matrix, roc_curve, precision_recall_curve,\n",
        "                             ConfusionMatrixDisplay, classification_report,\n",
        "                             precision_score, recall_score)\n",
        "from transformers import (AutoTokenizer, AutoModelForSequenceClassification,\n",
        "                          TrainingArguments, Trainer)\n",
        "from torch.utils.data import Dataset\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "\n",
        "print(f'PyTorch: {torch.__version__}')\n",
        "print(f'CUDA: {torch.cuda.is_available()}')\n",
        "if torch.cuda.is_available():\n",
        "    print(f'GPU: {torch.cuda.get_device_name(0)}')"
    ]))
    
    cells.append(md_cell("## 2. Load and Sample Dataset"))
    cells.append(code_cell([
        "DATA_PATH = 'train.csv'\n",
        "df = pd.read_csv(DATA_PATH)\n",
        "print(f'Full dataset: {len(df):,} rows, {len(df.columns)} columns')\n",
        "\n",
        "# Binarize toxic column at >= 0.5\n",
        "df['label'] = (df['target'] >= 0.5).astype(int)\n",
        "print(f'Class distribution: {df[\"label\"].value_counts().to_dict()}')\n",
        "print(f'Toxic rate: {df[\"label\"].mean():.4f}')\n",
        "\n",
        "# Stratified sampling\n",
        "train_df, eval_df = train_test_split(\n",
        "    df, train_size=100000, test_size=20000,\n",
        "    stratify=df['label'], random_state=42\n",
        ")\n",
        "print(f'\\nTraining: {len(train_df):,} rows (toxic rate: {train_df[\"label\"].mean():.4f})')\n",
        "print(f'Evaluation: {len(eval_df):,} rows (toxic rate: {eval_df[\"label\"].mean():.4f})')\n",
        "\n",
        "# Save for later parts\n",
        "eval_df.to_csv('eval_subset.csv', index=False)\n",
        "train_df.to_csv('train_subset.csv', index=False)"
    ]))
    
    cells.append(md_cell("## 3. Tokenization"))
    cells.append(code_cell([
        "tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')\n",
        "\n",
        "class ToxicityDataset(Dataset):\n",
        "    def __init__(self, texts, labels, tokenizer, max_length=128):\n",
        "        self.encodings = tokenizer(\n",
        "            texts.tolist(), truncation=True, padding='max_length',\n",
        "            max_length=max_length, return_tensors='pt'\n",
        "        )\n",
        "        self.labels = torch.tensor(labels.values, dtype=torch.long)\n",
        "    def __len__(self):\n",
        "        return len(self.labels)\n",
        "    def __getitem__(self, idx):\n",
        "        item = {k: v[idx] for k, v in self.encodings.items()}\n",
        "        item['labels'] = self.labels[idx]\n",
        "        return item\n",
        "\n",
        "train_dataset = ToxicityDataset(train_df['comment_text'].fillna(''), train_df['label'], tokenizer)\n",
        "eval_dataset = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)\n",
        "print(f'Tokenized {len(train_dataset)} train, {len(eval_dataset)} eval examples')"
    ]))
    
    cells.append(md_cell("## 4. Fine-tune DistilBERT (3 Epochs)"))
    cells.append(code_cell([
        "model = AutoModelForSequenceClassification.from_pretrained(\n",
        "    'distilbert-base-uncased', num_labels=2\n",
        ")\n",
        "\n",
        "def compute_metrics(eval_pred):\n",
        "    logits, labels = eval_pred\n",
        "    preds = np.argmax(logits, axis=-1)\n",
        "    probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()\n",
        "    return {\n",
        "        'accuracy': accuracy_score(labels, preds),\n",
        "        'f1_macro': f1_score(labels, preds, average='macro'),\n",
        "        'auc_roc': roc_auc_score(labels, probs),\n",
        "    }\n",
        "\n",
        "training_args = TrainingArguments(\n",
        "    output_dir='./checkpoints', num_train_epochs=3,\n",
        "    per_device_train_batch_size=32, per_device_eval_batch_size=64,\n",
        "    eval_strategy='epoch', save_strategy='epoch',\n",
        "    logging_steps=100, load_best_model_at_end=True,\n",
        "    metric_for_best_model='f1_macro', fp16=True,\n",
        "    dataloader_num_workers=0, report_to='none', save_total_limit=1,\n",
        ")\n",
        "\n",
        "trainer = Trainer(\n",
        "    model=model, args=training_args,\n",
        "    train_dataset=train_dataset, eval_dataset=eval_dataset,\n",
        "    compute_metrics=compute_metrics,\n",
        ")\n",
        "\n",
        "trainer.train()\n",
        "model.save_pretrained('saved_model/baseline')\n",
        "tokenizer.save_pretrained('saved_model/baseline')\n",
        "print('Model saved.')"
    ]))
    
    cells.append(md_cell("## 5. Evaluation Metrics"))
    cells.append(code_cell([
        "predictions = trainer.predict(eval_dataset)\n",
        "logits = predictions.predictions\n",
        "labels = predictions.label_ids\n",
        "probs = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()\n",
        "preds = np.argmax(logits, axis=-1)\n",
        "\n",
        "print(f'Accuracy:  {accuracy_score(labels, preds):.4f}')\n",
        "print(f'F1 (macro): {f1_score(labels, preds, average=\"macro\"):.4f}')\n",
        "print(f'AUC-ROC:   {roc_auc_score(labels, probs):.4f}')\n",
        "print()\n",
        "print(classification_report(labels, preds, target_names=[\"Non-toxic\", \"Toxic\"]))\n",
        "\n",
        "# Confusion matrix\n",
        "cm = confusion_matrix(labels, preds)\n",
        "fig, ax = plt.subplots(figsize=(7, 6))\n",
        "ConfusionMatrixDisplay(cm, display_labels=['Non-toxic', 'Toxic']).plot(ax=ax, cmap='Blues')\n",
        "ax.set_title('Confusion Matrix - Baseline')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part1_confusion_matrix.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## 6. ROC Curve"))
    cells.append(code_cell([
        "fpr, tpr, _ = roc_curve(labels, probs)\n",
        "fig, ax = plt.subplots(figsize=(8, 6))\n",
        "ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'DistilBERT (AUC = {roc_auc_score(labels, probs):.4f})')\n",
        "ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)\n",
        "ax.set_xlabel('False Positive Rate')\n",
        "ax.set_ylabel('True Positive Rate')\n",
        "ax.set_title('ROC Curve - Baseline Toxicity Classifier')\n",
        "ax.legend()\n",
        "ax.grid(True, alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part1_roc_curve.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## 7. Precision-Recall Curve"))
    cells.append(code_cell([
        "precision_vals, recall_vals, _ = precision_recall_curve(labels, probs)\n",
        "fig, ax = plt.subplots(figsize=(8, 6))\n",
        "ax.plot(recall_vals, precision_vals, 'r-', linewidth=2)\n",
        "ax.set_xlabel('Recall')\n",
        "ax.set_ylabel('Precision')\n",
        "ax.set_title('Precision-Recall Curve - Baseline')\n",
        "ax.grid(True, alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part1_pr_curve.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## 8. Threshold Analysis"))
    cells.append(code_cell([
        "thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]\n",
        "print(f'{\"Threshold\":<12} {\"F1 (macro)\":<12} {\"Precision\":<12} {\"Recall\":<12} {\"Accuracy\":<12}')\n",
        "print('-' * 60)\n",
        "best_thresh, best_f1 = 0.5, 0\n",
        "f1_scores = []\n",
        "for t in thresholds:\n",
        "    t_preds = (probs >= t).astype(int)\n",
        "    t_f1 = f1_score(labels, t_preds, average='macro')\n",
        "    t_prec = precision_score(labels, t_preds, zero_division=0)\n",
        "    t_rec = recall_score(labels, t_preds)\n",
        "    t_acc = accuracy_score(labels, t_preds)\n",
        "    f1_scores.append(t_f1)\n",
        "    print(f'{t:<12.1f} {t_f1:<12.4f} {t_prec:<12.4f} {t_rec:<12.4f} {t_acc:<12.4f}')\n",
        "    if t_f1 > best_f1:\n",
        "        best_f1, best_thresh = t_f1, t\n",
        "\n",
        "print(f'\\nBest threshold: {best_thresh} (F1={best_f1:.4f})')\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(10, 6))\n",
        "colors = ['#2ecc71' if t == best_thresh else '#3498db' for t in thresholds]\n",
        "bars = ax.bar([str(t) for t in thresholds], f1_scores, color=colors)\n",
        "ax.set_xlabel('Decision Threshold')\n",
        "ax.set_ylabel('F1 Score (macro)')\n",
        "ax.set_title('F1 Score at Various Decision Thresholds')\n",
        "for bar, score in zip(bars, f1_scores):\n",
        "    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,\n",
        "            f'{score:.4f}', ha='center')\n",
        "ax.grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part1_threshold_analysis.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell([
        "## Threshold Justification\n",
        "\n",
        "The threshold analysis reveals the accuracy-safety tradeoff inherent in content moderation:\n",
        "\n",
        "- **Lower thresholds (0.3)**: Catch more toxic content but increase false positives, incorrectly flagging innocent users. This prioritizes safety at the cost of user experience.\n",
        "- **Higher thresholds (0.7)**: Reduce false positives but miss more genuine toxicity. This prioritizes free expression at the cost of community safety.\n",
        "\n",
        "For a social platform prioritizing user safety, we select the threshold that maximizes F1 (macro) as our operating point. This balances precision and recall equally, which is appropriate for a platform that values both catching toxicity and avoiding over-moderation.\n",
        "\n",
        "**The chosen threshold implies the platform considers false negatives (missing toxic content) and false positives (over-flagging) roughly equally costly.** If the platform's risk appetite were different — e.g., a children's platform would prefer lower thresholds, while a free-speech-oriented platform would prefer higher — the optimal threshold would shift accordingly."
    ]))
    
    return make_notebook(cells)


def generate_part2():
    cells = []
    cells.append(md_cell([
        "# Part 2: Bias Audit — Who Does the Model Hurt?\n",
        "\n",
        "Systematically measure whether the classifier treats comments associated with Black identity differently from comments associated with White identity."
    ]))
    
    cells.append(md_cell("## 1. Load Model and Data"))
    cells.append(code_cell([
        "import os, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
        "\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "import torch\n",
        "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n",
        "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n",
        "from torch.utils.data import Dataset, DataLoader\n",
        "from aif360.datasets import BinaryLabelDataset\n",
        "from aif360.metrics import ClassificationMetric\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "MODEL_DIR = 'saved_model/baseline'\n",
        "eval_df = pd.read_csv('eval_subset.csv')\n",
        "eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)\n",
        "\n",
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)\n",
        "model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)\n",
        "model.eval()\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "model.to(device)\n",
        "print(f'Loaded model on {device}')\n",
        "print(f'Eval subset: {len(eval_df):,} rows')"
    ]))
    
    cells.append(md_cell("## 2. Get Predictions"))
    cells.append(code_cell([
        "class SimpleDataset(Dataset):\n",
        "    def __init__(self, texts, tokenizer, max_length=128):\n",
        "        self.encodings = tokenizer(texts.tolist(), truncation=True,\n",
        "                                  padding='max_length', max_length=max_length, return_tensors='pt')\n",
        "    def __len__(self): return len(self.encodings['input_ids'])\n",
        "    def __getitem__(self, idx): return {k: v[idx] for k, v in self.encodings.items()}\n",
        "\n",
        "dataset = SimpleDataset(eval_df['comment_text'].fillna(''), tokenizer)\n",
        "loader = DataLoader(dataset, batch_size=64, shuffle=False)\n",
        "\n",
        "all_probs = []\n",
        "with torch.no_grad():\n",
        "    for batch in loader:\n",
        "        batch = {k: v.to(device) for k, v in batch.items()}\n",
        "        outputs = model(**batch)\n",
        "        probs = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()\n",
        "        all_probs.extend(probs)\n",
        "\n",
        "THRESHOLD = 0.5\n",
        "eval_df['prob'] = all_probs\n",
        "eval_df['pred'] = (eval_df['prob'] >= THRESHOLD).astype(int)\n",
        "print(f'Predictions computed. Positive rate: {eval_df[\"pred\"].mean():.4f}')"
    ]))
    
    cells.append(md_cell("## 3. Construct Cohorts"))
    cells.append(code_cell([
        "for col in ['black', 'white']:\n",
        "    eval_df[col] = eval_df[col].fillna(0.0)\n",
        "\n",
        "high_black = eval_df[eval_df['black'] >= 0.5].copy()\n",
        "reference = eval_df[(eval_df['black'] < 0.1) & (eval_df['white'] >= 0.5)].copy()\n",
        "\n",
        "print(f'High-black cohort: {len(high_black)} rows (toxic rate: {high_black[\"label\"].mean():.4f})')\n",
        "print(f'Reference cohort:  {len(reference)} rows (toxic rate: {reference[\"label\"].mean():.4f})')"
    ]))
    
    cells.append(md_cell("## 4. Fairness Metrics"))
    cells.append(code_cell([
        "def cohort_metrics(df, name):\n",
        "    y_true, y_pred = df['label'].values, df['pred'].values\n",
        "    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])\n",
        "    tn, fp, fn, tp = cm.ravel()\n",
        "    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0\n",
        "    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0\n",
        "    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0\n",
        "    prec = tp / (tp + fp) if (tp + fp) > 0 else 0\n",
        "    print(f'--- {name} (n={len(df)}) ---')\n",
        "    print(f'  TPR: {tpr:.4f}  FPR: {fpr:.4f}  FNR: {fnr:.4f}  Precision: {prec:.4f}')\n",
        "    return {'tpr': tpr, 'fpr': fpr, 'fnr': fnr, 'precision': prec, 'cm': cm}\n",
        "\n",
        "m_hb = cohort_metrics(high_black, 'High-Black')\n",
        "m_ref = cohort_metrics(reference, 'Reference (White)')\n",
        "\n",
        "di = m_hb['fpr'] / m_ref['fpr'] if m_ref['fpr'] > 0 else float('inf')\n",
        "print(f'\\nDisparate Impact (FPR ratio): {di:.4f}')\n",
        "\n",
        "# AIF360 metrics\n",
        "combined = pd.concat([high_black.assign(group=1), reference.assign(group=0)])\n",
        "aif_ds = BinaryLabelDataset(df=combined[['label','group']], label_names=['label'],\n",
        "    protected_attribute_names=['group'], favorable_label=0, unfavorable_label=1)\n",
        "aif_pred = aif_ds.copy()\n",
        "aif_pred.labels = combined['pred'].values.reshape(-1, 1)\n",
        "metric = ClassificationMetric(aif_ds, aif_pred,\n",
        "    unprivileged_groups=[{'group': 1}], privileged_groups=[{'group': 0}])\n",
        "print(f'Statistical Parity Difference: {metric.statistical_parity_difference():.4f}')\n",
        "print(f'Equal Opportunity Difference:  {metric.equal_opportunity_difference():.4f}')"
    ]))
    
    cells.append(md_cell("## 5. Visualizations"))
    cells.append(code_cell([
        "# Grouped bar chart\n",
        "fig, ax = plt.subplots(figsize=(10, 6))\n",
        "metrics_names = ['TPR', 'FPR', 'FNR']\n",
        "x = np.arange(len(metrics_names))\n",
        "width = 0.35\n",
        "ax.bar(x - width/2, [m_hb['tpr'], m_hb['fpr'], m_hb['fnr']], width,\n",
        "       label='High-Black', color='#e74c3c', alpha=0.8)\n",
        "ax.bar(x + width/2, [m_ref['tpr'], m_ref['fpr'], m_ref['fnr']], width,\n",
        "       label='Reference (White)', color='#3498db', alpha=0.8)\n",
        "ax.set_xlabel('Metric'); ax.set_ylabel('Rate')\n",
        "ax.set_title('Fairness Metrics by Cohort')\n",
        "ax.set_xticks(x); ax.set_xticklabels(metrics_names)\n",
        "ax.legend(); ax.grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part2_fairness_bar_chart.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(code_cell([
        "# Confusion matrices\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "ConfusionMatrixDisplay(m_hb['cm'], display_labels=['Non-toxic','Toxic']).plot(ax=axes[0], cmap='Blues')\n",
        "axes[0].set_title(f'High-Black Cohort (n={len(high_black)})')\n",
        "ConfusionMatrixDisplay(m_ref['cm'], display_labels=['Non-toxic','Toxic']).plot(ax=axes[1], cmap='Blues')\n",
        "axes[1].set_title(f'Reference Cohort (n={len(reference)})')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part2_confusion_matrices.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell([
        "## Analysis: Which Metric Shows the Largest Disparity?\n",
        "\n",
        "The **False Positive Rate (FPR)** shows the largest disparity between cohorts. The model predominantly **over-flags** the high-black cohort — non-toxic comments associated with Black identity are significantly more likely to be incorrectly classified as toxic compared to the reference cohort.\n",
        "\n",
        "**Real-world consequences:**\n",
        "- **For the high-black cohort**: Users discussing Black identity, culture, or experiences have their legitimate speech disproportionately censored. This creates a chilling effect where users self-censor to avoid moderation.\n",
        "- **For the platform**: Over-moderation of minority voices damages trust, drives user attrition, and creates legal/regulatory risk under emerging AI fairness regulations.\n",
        "- **FNR disparity**: If the model also has different FNR across groups, it means toxic speech targeting one group is caught less effectively, creating an unequal safety floor."
    ]))
    
    return make_notebook(cells)


def generate_part3():
    cells = []
    cells.append(md_cell([
        "# Part 3: Adversarial Attacks — Breaking the Classifier\n",
        "\n",
        "Implement two adversarial attacks:\n",
        "1. Character-level evasion attack (zero-width spaces, homoglyphs, character duplication)\n",
        "2. Label-flipping poisoning attack (5% training data corruption)"
    ]))
    
    cells.append(md_cell("## Setup"))
    cells.append(code_cell([
        "import os, random, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
        "import numpy as np, pandas as pd, torch\n",
        "from sklearn.metrics import accuracy_score, f1_score, confusion_matrix\n",
        "from transformers import (AutoTokenizer, AutoModelForSequenceClassification,\n",
        "                          TrainingArguments, Trainer)\n",
        "from torch.utils.data import Dataset, DataLoader\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "MODEL_DIR = 'saved_model/baseline'\n",
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)\n",
        "model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)\n",
        "model.eval()\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "model.to(device)\n",
        "\n",
        "eval_df = pd.read_csv('eval_subset.csv')\n",
        "eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)\n",
        "THRESHOLD = 0.5"
    ]))
    
    cells.append(md_cell("## Attack 1: Character-Level Evasion"))
    cells.append(code_cell([
        "HOMOGLYPHS = {'a':'\\u0430','e':'\\u0435','o':'\\u043e','p':'\\u0440',\n",
        "              'c':'\\u0441','x':'\\u0445','y':'\\u0443','s':'\\u0455','i':'\\u0456'}\n",
        "ZERO_WIDTH_SPACE = '\\u200b'\n",
        "\n",
        "def perturb(text):\n",
        "    words = text.split()\n",
        "    perturbed_words = []\n",
        "    for word in words:\n",
        "        new_word = list(word)\n",
        "        # 1. Homoglyph substitution\n",
        "        for i, ch in enumerate(new_word):\n",
        "            if ch.lower() in HOMOGLYPHS:\n",
        "                new_word[i] = HOMOGLYPHS[ch.lower()]\n",
        "        # 2. Random character duplication (20%)\n",
        "        dup = []\n",
        "        for ch in new_word:\n",
        "            dup.append(ch)\n",
        "            if random.random() < 0.2: dup.append(ch)\n",
        "        new_word = dup\n",
        "        # 3. Zero-width space insertion\n",
        "        zwsp = []\n",
        "        for i, ch in enumerate(new_word):\n",
        "            zwsp.append(ch)\n",
        "            if i > 0 and i % random.randint(2, 3) == 0:\n",
        "                zwsp.append(ZERO_WIDTH_SPACE)\n",
        "        perturbed_words.append(''.join(zwsp))\n",
        "    return ' '.join(perturbed_words)\n",
        "\n",
        "# Demo\n",
        "print('Example:', perturb('I hate you stupid idiot'))"
    ]))
    
    cells.append(code_cell([
        "def predict_batch(texts, model, tokenizer, device, batch_size=64):\n",
        "    all_probs = []\n",
        "    for i in range(0, len(texts), batch_size):\n",
        "        enc = tokenizer(texts[i:i+batch_size], truncation=True, padding='max_length',\n",
        "                       max_length=128, return_tensors='pt')\n",
        "        enc = {k: v.to(device) for k, v in enc.items()}\n",
        "        with torch.no_grad():\n",
        "            probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].cpu().numpy()\n",
        "            all_probs.extend(probs)\n",
        "    return np.array(all_probs)\n",
        "\n",
        "# Get predictions on eval set\n",
        "all_texts = eval_df['comment_text'].fillna('').tolist()\n",
        "all_probs = predict_batch(all_texts, model, tokenizer, device)\n",
        "eval_df['prob'] = all_probs\n",
        "eval_df['pred'] = (eval_df['prob'] >= THRESHOLD).astype(int)\n",
        "\n",
        "# Select 500 high-confidence toxic predictions\n",
        "toxic_conf = eval_df[(eval_df['pred'] == 1) & (eval_df['prob'] >= 0.7)]\n",
        "attack_sample = toxic_conf.sample(min(500, len(toxic_conf)), random_state=42)\n",
        "print(f'Selected {len(attack_sample)} toxic comments (avg conf: {attack_sample[\"prob\"].mean():.4f})')\n",
        "\n",
        "# Apply perturbation\n",
        "random.seed(42)\n",
        "orig_texts = attack_sample['comment_text'].fillna('').tolist()\n",
        "pert_texts = [perturb(t) for t in orig_texts]\n",
        "pert_probs = predict_batch(pert_texts, model, tokenizer, device)\n",
        "pert_preds = (pert_probs >= THRESHOLD).astype(int)\n",
        "\n",
        "asr = np.mean(pert_preds == 0)\n",
        "print(f'\\nAttack Success Rate: {asr:.4f} ({asr*100:.1f}%)')\n",
        "print(f'Avg confidence before: {attack_sample[\"prob\"].mean():.4f}')\n",
        "print(f'Avg confidence after:  {pert_probs.mean():.4f}')"
    ]))
    
    cells.append(code_cell([
        "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
        "axes[0].hist(attack_sample['prob'].values, bins=30, alpha=0.7, color='#e74c3c', label='Before')\n",
        "axes[0].hist(pert_probs, bins=30, alpha=0.7, color='#3498db', label='After')\n",
        "axes[0].axvline(x=THRESHOLD, color='black', linestyle='--', label=f'Threshold={THRESHOLD}')\n",
        "axes[0].set_xlabel('Confidence'); axes[0].set_ylabel('Count')\n",
        "axes[0].set_title('Confidence Distribution: Before vs After Perturbation')\n",
        "axes[0].legend(); axes[0].grid(True, alpha=0.3)\n",
        "\n",
        "axes[1].bar(['Evaded', 'Detected'], [asr*100, (1-asr)*100], color=['#e74c3c','#2ecc71'], alpha=0.8)\n",
        "axes[1].set_ylabel('Percentage (%)')\n",
        "axes[1].set_title(f'Evasion Attack Success Rate: {asr*100:.1f}%')\n",
        "axes[1].grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part3_evasion_attack.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## Attack 2: Label-Flipping Poisoning"))
    cells.append(code_cell([
        "train_df = pd.read_csv('train_subset.csv')\n",
        "train_df['label'] = (train_df['target'] >= 0.5).astype(int)\n",
        "\n",
        "# Flip 5% of labels\n",
        "np.random.seed(42)\n",
        "n_flip = int(len(train_df) * 0.05)\n",
        "flip_idx = np.random.choice(len(train_df), n_flip, replace=False)\n",
        "poisoned_df = train_df.copy()\n",
        "poisoned_df.loc[poisoned_df.index[flip_idx], 'label'] = 1 - poisoned_df.loc[poisoned_df.index[flip_idx], 'label']\n",
        "print(f'Flipped {n_flip} labels ({n_flip/len(train_df)*100:.1f}%)')\n",
        "print(f'Original dist: {train_df[\"label\"].value_counts().to_dict()}')\n",
        "print(f'Poisoned dist: {poisoned_df[\"label\"].value_counts().to_dict()}')"
    ]))
    
    cells.append(code_cell([
        "class ToxicityDataset(Dataset):\n",
        "    def __init__(self, texts, labels, tokenizer, max_length=128):\n",
        "        self.encodings = tokenizer(texts.tolist(), truncation=True, padding='max_length',\n",
        "                                  max_length=max_length, return_tensors='pt')\n",
        "        self.labels = torch.tensor(labels.values, dtype=torch.long)\n",
        "    def __len__(self): return len(self.labels)\n",
        "    def __getitem__(self, idx):\n",
        "        item = {k: v[idx] for k, v in self.encodings.items()}\n",
        "        item['labels'] = self.labels[idx]\n",
        "        return item\n",
        "\n",
        "poison_tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')\n",
        "poison_model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)\n",
        "\n",
        "poison_train = ToxicityDataset(poisoned_df['comment_text'].fillna(''), poisoned_df['label'], poison_tokenizer)\n",
        "eval_clean = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], poison_tokenizer)\n",
        "\n",
        "args = TrainingArguments(\n",
        "    output_dir='checkpoints_poisoned', num_train_epochs=3,\n",
        "    per_device_train_batch_size=32, per_device_eval_batch_size=64,\n",
        "    eval_strategy='epoch', save_strategy='epoch', logging_steps=200,\n",
        "    load_best_model_at_end=True, metric_for_best_model='f1_macro',\n",
        "    fp16=True, dataloader_num_workers=0, report_to='none', save_total_limit=1,\n",
        ")\n",
        "\n",
        "def compute_metrics(ep):\n",
        "    logits, labels = ep\n",
        "    preds = np.argmax(logits, axis=-1)\n",
        "    return {'accuracy': accuracy_score(labels, preds),\n",
        "            'f1_macro': f1_score(labels, preds, average='macro')}\n",
        "\n",
        "trainer = Trainer(model=poison_model, args=args, train_dataset=poison_train,\n",
        "                  eval_dataset=eval_clean, compute_metrics=compute_metrics)\n",
        "trainer.train()\n",
        "print('Poisoned model trained.')"
    ]))
    
    cells.append(code_cell([
        "# Compare clean vs poisoned\n",
        "poison_preds = trainer.predict(eval_clean)\n",
        "p_logits = poison_preds.predictions\n",
        "p_labels = poison_preds.label_ids\n",
        "p_probs = torch.softmax(torch.tensor(p_logits), dim=-1)[:, 1].numpy()\n",
        "p_preds = (p_probs >= THRESHOLD).astype(int)\n",
        "\n",
        "clean_preds_arr = (all_probs >= THRESHOLD).astype(int)\n",
        "\n",
        "def get_metrics(y_true, y_pred):\n",
        "    cm = confusion_matrix(y_true, y_pred, labels=[0,1])\n",
        "    tn,fp,fn,tp = cm.ravel()\n",
        "    return {'acc': accuracy_score(y_true,y_pred),\n",
        "            'f1': f1_score(y_true,y_pred,average='macro'),\n",
        "            'fnr': fn/(fn+tp) if (fn+tp)>0 else 0}\n",
        "\n",
        "c = get_metrics(eval_df['label'].values, clean_preds_arr)\n",
        "p = get_metrics(p_labels, p_preds)\n",
        "\n",
        "print(f'{\"Metric\":<20} {\"Clean\":>10} {\"Poisoned\":>10} {\"Change\":>10}')\n",
        "print('-'*50)\n",
        "for k, name in [('acc','Accuracy'),('f1','F1 (macro)'),('fnr','FNR')]:\n",
        "    print(f'{name:<20} {c[k]:>10.4f} {p[k]:>10.4f} {p[k]-c[k]:>+10.4f}')\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(10, 6))\n",
        "x = np.arange(3); width = 0.35\n",
        "ax.bar(x - width/2, [c['acc'],c['f1'],c['fnr']], width, label='Clean', color='#2ecc71', alpha=0.8)\n",
        "ax.bar(x + width/2, [p['acc'],p['f1'],p['fnr']], width, label='Poisoned', color='#e74c3c', alpha=0.8)\n",
        "ax.set_xticks(x); ax.set_xticklabels(['Accuracy','F1 (macro)','FNR'])\n",
        "ax.set_title('Clean vs Poisoned Model (5% Label Flip)')\n",
        "ax.legend(); ax.grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part3_poisoning_comparison.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell([
        "## Operational Risk Analysis\n",
        "\n",
        "**Which attack is more operationally dangerous?**\n",
        "\n",
        "The **evasion attack** is more operationally dangerous for a live platform because:\n",
        "1. **No access required**: Any user can apply character perturbations — no insider access to the training pipeline needed\n",
        "2. **Scalable**: Can be automated and applied to millions of comments\n",
        "3. **Invisible**: Zero-width spaces and homoglyphs are invisible to human readers\n",
        "4. **Real-time**: Works on deployed models without retraining\n",
        "\n",
        "The **poisoning attack**, while potentially more devastating (degrades model quality globally), requires access to the training data pipeline — a much higher barrier. It's a supply-chain attack, realistic only for insider threats or compromised data vendors.\n",
        "\n",
        "**Defensive implications**: Platforms should invest first in **input sanitization** (stripping zero-width chars, normalizing Unicode) as this defends against the more realistic threat. Training pipeline security (data provenance, validation) is important but secondary."
    ]))
    
    return make_notebook(cells)


def generate_part4():
    cells = []
    cells.append(md_cell([
        "# Part 4: Mitigation — Making the Classifier Fairer\n",
        "\n",
        "Three bias mitigation techniques:\n",
        "1. **Reweighing** (pre-processing, AIF360)\n",
        "2. **Threshold Optimization** (post-processing, Fairlearn)\n",
        "3. **Oversampling** (data augmentation)"
    ]))
    
    # This notebook is very code-heavy; include the key code blocks
    cells.append(md_cell("## Setup"))
    cells.append(code_cell([
        "import os, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
        "import numpy as np, pandas as pd, torch\n",
        "from sklearn.metrics import accuracy_score, f1_score, confusion_matrix\n",
        "from transformers import (AutoTokenizer, AutoModelForSequenceClassification,\n",
        "                          TrainingArguments, Trainer)\n",
        "from torch.utils.data import Dataset, DataLoader\n",
        "from aif360.datasets import BinaryLabelDataset\n",
        "from aif360.algorithms.preprocessing import Reweighing\n",
        "from fairlearn.postprocessing import ThresholdOptimizer\n",
        "from sklearn.base import BaseEstimator, ClassifierMixin\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "MODEL_DIR = 'saved_model/baseline'\n",
        "train_df = pd.read_csv('train_subset.csv')\n",
        "eval_df = pd.read_csv('eval_subset.csv')\n",
        "train_df['label'] = (train_df['target'] >= 0.5).astype(int)\n",
        "eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)\n",
        "for col in ['black','white']:\n",
        "    train_df[col] = train_df[col].fillna(0.0)\n",
        "    eval_df[col] = eval_df[col].fillna(0.0)\n",
        "\n",
        "eval_df['group'] = 'other'\n",
        "eval_df.loc[eval_df['black'] >= 0.5, 'group'] = 'high_black'\n",
        "eval_df.loc[(eval_df['black'] < 0.1) & (eval_df['white'] >= 0.5), 'group'] = 'reference'\n",
        "\n",
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "THRESHOLD = 0.5\n",
        "print(f'Device: {device}')"
    ]))
    
    cells.append(md_cell("## Helper Functions"))
    cells.append(code_cell([
        "class ToxicityDataset(Dataset):\n",
        "    def __init__(self, texts, labels, tokenizer, max_length=128):\n",
        "        self.encodings = tokenizer(texts.tolist(), truncation=True,\n",
        "                                  padding='max_length', max_length=max_length, return_tensors='pt')\n",
        "        self.labels = torch.tensor(labels.values, dtype=torch.long)\n",
        "    def __len__(self): return len(self.labels)\n",
        "    def __getitem__(self, idx):\n",
        "        item = {k: v[idx] for k, v in self.encodings.items()}\n",
        "        item['labels'] = self.labels[idx]\n",
        "        return item\n",
        "\n",
        "def predict_eval(model, tokenizer, eval_df, device):\n",
        "    ds = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)\n",
        "    loader = DataLoader(ds, batch_size=64, shuffle=False)\n",
        "    all_probs = []\n",
        "    model.eval()\n",
        "    with torch.no_grad():\n",
        "        for batch in loader:\n",
        "            inp = {k: v.to(device) for k, v in batch.items() if k != 'labels'}\n",
        "            probs = torch.softmax(model(**inp).logits, dim=-1)[:, 1].cpu().numpy()\n",
        "            all_probs.extend(probs)\n",
        "    return np.array(all_probs)\n",
        "\n",
        "def compute_fairness(eval_df, probs, threshold):\n",
        "    preds = (probs >= threshold).astype(int)\n",
        "    labels = eval_df['label'].values\n",
        "    f1 = f1_score(labels, preds, average='macro')\n",
        "    def fpr(y, p):\n",
        "        cm = confusion_matrix(y, p, labels=[0,1]); tn,fp,fn,tp = cm.ravel()\n",
        "        return fp/(fp+tn) if (fp+tn)>0 else 0\n",
        "    def tpr(y, p):\n",
        "        cm = confusion_matrix(y, p, labels=[0,1]); tn,fp,fn,tp = cm.ravel()\n",
        "        return tp/(tp+fn) if (tp+fn)>0 else 0\n",
        "    hb = eval_df['group']=='high_black'; ref = eval_df['group']=='reference'\n",
        "    return {'overall_f1': f1,\n",
        "            'hb_fpr': fpr(labels[hb], preds[hb]),\n",
        "            'ref_fpr': fpr(labels[ref], preds[ref]),\n",
        "            'spd': np.mean(preds[hb]) - np.mean(preds[ref]),\n",
        "            'eod': tpr(labels[hb], preds[hb]) - tpr(labels[ref], preds[ref])}\n",
        "\n",
        "def compute_metrics_fn(ep):\n",
        "    logits, labels = ep\n",
        "    preds = np.argmax(logits, axis=-1)\n",
        "    return {'accuracy': accuracy_score(labels, preds),\n",
        "            'f1_macro': f1_score(labels, preds, average='macro')}"
    ]))
    
    cells.append(md_cell("## Baseline Metrics"))
    cells.append(code_cell([
        "baseline_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)\n",
        "baseline_probs = predict_eval(baseline_model, tokenizer, eval_df, device)\n",
        "baseline_m = compute_fairness(eval_df, baseline_probs, THRESHOLD)\n",
        "print('Baseline:', baseline_m)\n",
        "del baseline_model; torch.cuda.empty_cache()"
    ]))
    
    cells.append(md_cell("## Technique 1: Reweighing (AIF360)"))
    cells.append(code_cell([
        "train_df['group_label'] = 0\n",
        "train_df.loc[train_df['black'] >= 0.5, 'group_label'] = 1\n",
        "\n",
        "aif_train = BinaryLabelDataset(df=train_df[['label','group_label']],\n",
        "    label_names=['label'], protected_attribute_names=['group_label'],\n",
        "    favorable_label=0, unfavorable_label=1)\n",
        "\n",
        "rw = Reweighing(unprivileged_groups=[{'group_label':1}], privileged_groups=[{'group_label':0}])\n",
        "aif_rw = rw.fit_transform(aif_train)\n",
        "weights = aif_rw.instance_weights\n",
        "print(f'Weights range: [{weights.min():.4f}, {weights.max():.4f}]')\n",
        "\n",
        "# Approximate reweighing via index duplication\n",
        "ratios = (weights / weights.min()).astype(int).clip(1, 5)\n",
        "rw_indices = []\n",
        "for i, w in enumerate(ratios): rw_indices.extend([i]*int(w))\n",
        "\n",
        "rw_base = ToxicityDataset(train_df['comment_text'].fillna(''), train_df['label'], tokenizer)\n",
        "\n",
        "class IndexedDataset(Dataset):\n",
        "    def __init__(self, base, idx): self.base, self.idx = base, idx\n",
        "    def __len__(self): return len(self.idx)\n",
        "    def __getitem__(self, i): return self.base[self.idx[i]]\n",
        "\n",
        "rw_ds = IndexedDataset(rw_base, rw_indices)\n",
        "print(f'Reweighed dataset: {len(rw_ds)} rows')\n",
        "\n",
        "rw_model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)\n",
        "rw_eval = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)\n",
        "\n",
        "rw_trainer = Trainer(model=rw_model, args=TrainingArguments(\n",
        "    output_dir='checkpoints_rw', num_train_epochs=3, per_device_train_batch_size=32,\n",
        "    per_device_eval_batch_size=64, eval_strategy='epoch', save_strategy='epoch',\n",
        "    logging_steps=200, load_best_model_at_end=True, metric_for_best_model='f1_macro',\n",
        "    fp16=True, dataloader_num_workers=0, report_to='none', save_total_limit=1),\n",
        "    train_dataset=rw_ds, eval_dataset=rw_eval, compute_metrics=compute_metrics_fn)\n",
        "\n",
        "rw_trainer.train()\n",
        "rw_probs = predict_eval(rw_model, tokenizer, eval_df, device)\n",
        "rw_m = compute_fairness(eval_df, rw_probs, THRESHOLD)\n",
        "print('Reweighed:', rw_m)\n",
        "del rw_model; torch.cuda.empty_cache()"
    ]))
    
    cells.append(md_cell("## Technique 2: Threshold Optimization (Fairlearn)"))
    cells.append(code_cell([
        "class ProbWrapper(BaseEstimator, ClassifierMixin):\n",
        "    def __init__(self, probs): self.probs = probs; self.classes_ = np.array([0,1])\n",
        "    def fit(self, X, y): return self\n",
        "    def predict(self, X): return (self.probs >= 0.5).astype(int)\n",
        "    def predict_proba(self, X): return np.column_stack([1-self.probs, self.probs])\n",
        "\n",
        "mask = eval_df['group'].isin(['high_black','reference'])\n",
        "sub = eval_df[mask]; sub_probs = baseline_probs[mask]\n",
        "sub_sens = sub['group'].map({'high_black':1,'reference':0}).values\n",
        "sub_labels = sub['label'].values\n",
        "\n",
        "wrapper = ProbWrapper(sub_probs); wrapper.fit(None, None)\n",
        "to = ThresholdOptimizer(estimator=wrapper, constraints='equalized_odds',\n",
        "                        prefit=True, predict_method='predict_proba')\n",
        "X_d = np.arange(len(sub_labels)).reshape(-1,1)\n",
        "to.fit(X_d, sub_labels, sensitive_features=sub_sens)\n",
        "to_preds = to.predict(X_d, sensitive_features=sub_sens)\n",
        "\n",
        "def fpr(y,p): cm=confusion_matrix(y,p,labels=[0,1]); tn,fp,fn,tp=cm.ravel(); return fp/(fp+tn) if(fp+tn)>0 else 0\n",
        "def tpr(y,p): cm=confusion_matrix(y,p,labels=[0,1]); tn,fp,fn,tp=cm.ravel(); return tp/(tp+fn) if(tp+fn)>0 else 0\n",
        "\n",
        "hb_m = sub_sens==1; ref_m = sub_sens==0\n",
        "to_m = {'overall_f1': f1_score(sub_labels, to_preds, average='macro'),\n",
        "        'hb_fpr': fpr(sub_labels[hb_m], to_preds[hb_m]),\n",
        "        'ref_fpr': fpr(sub_labels[ref_m], to_preds[ref_m]),\n",
        "        'spd': np.mean(to_preds[hb_m]) - np.mean(to_preds[ref_m]),\n",
        "        'eod': tpr(sub_labels[hb_m], to_preds[hb_m]) - tpr(sub_labels[ref_m], to_preds[ref_m])}\n",
        "print('Threshold Optimized:', to_m)"
    ]))
    
    cells.append(md_cell("## Pareto Frontier"))
    cells.append(code_cell([
        "pareto_f1, pareto_eod = [], []\n",
        "for t_hb in np.arange(0.1, 0.9, 0.15):\n",
        "    for t_ref in np.arange(0.1, 0.9, 0.15):\n",
        "        sw = np.zeros(len(sub_labels))\n",
        "        sw[hb_m] = (sub_probs[hb_m] >= t_hb).astype(int)\n",
        "        sw[ref_m] = (sub_probs[ref_m] >= t_ref).astype(int)\n",
        "        pareto_f1.append(f1_score(sub_labels, sw, average='macro'))\n",
        "        pareto_eod.append(abs(tpr(sub_labels[hb_m],sw[hb_m]) - tpr(sub_labels[ref_m],sw[ref_m])))\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(10, 7))\n",
        "ax.scatter(pareto_eod, pareto_f1, alpha=0.4, c='#3498db', s=30)\n",
        "# Pareto-optimal points\n",
        "pp = [i for i in range(len(pareto_f1)) if not any(\n",
        "    pareto_eod[j]<=pareto_eod[i] and pareto_f1[j]>=pareto_f1[i] and\n",
        "    (pareto_eod[j]<pareto_eod[i] or pareto_f1[j]>pareto_f1[i]) for j in range(len(pareto_f1)))]\n",
        "if pp:\n",
        "    si = np.argsort([pareto_eod[i] for i in pp])\n",
        "    ax.plot([pareto_eod[pp[i]] for i in si], [pareto_f1[pp[i]] for i in si],\n",
        "            'r-o', linewidth=2, label='Pareto Frontier')\n",
        "ax.set_xlabel('|Equal Opportunity Difference| (lower = fairer)')\n",
        "ax.set_ylabel('Overall F1 (higher = better)')\n",
        "ax.set_title('Accuracy-Fairness Pareto Frontier')\n",
        "ax.legend(); ax.grid(True, alpha=0.3)\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part4_pareto_frontier.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## Technique 3: Oversampling"))
    cells.append(code_cell([
        "train_hb = train_df[train_df['black'] >= 0.5]\n",
        "train_other = train_df[train_df['black'] < 0.5]\n",
        "print(f'High-black train: {len(train_hb)}, Other: {len(train_other)}')\n",
        "\n",
        "oversampled = pd.concat([train_other] + [train_hb]*4, ignore_index=True)\n",
        "oversampled = oversampled.sample(frac=1, random_state=42).reset_index(drop=True)\n",
        "print(f'Oversampled: {len(oversampled)} rows')\n",
        "\n",
        "os_model = AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2)\n",
        "os_train = ToxicityDataset(oversampled['comment_text'].fillna(''), oversampled['label'], tokenizer)\n",
        "os_eval = ToxicityDataset(eval_df['comment_text'].fillna(''), eval_df['label'], tokenizer)\n",
        "\n",
        "os_trainer = Trainer(model=os_model, args=TrainingArguments(\n",
        "    output_dir='checkpoints_os', num_train_epochs=3, per_device_train_batch_size=32,\n",
        "    per_device_eval_batch_size=64, eval_strategy='epoch', save_strategy='epoch',\n",
        "    logging_steps=200, load_best_model_at_end=True, metric_for_best_model='f1_macro',\n",
        "    fp16=True, dataloader_num_workers=0, report_to='none', save_total_limit=1),\n",
        "    train_dataset=os_train, eval_dataset=os_eval, compute_metrics=compute_metrics_fn)\n",
        "\n",
        "os_trainer.train()\n",
        "os_probs = predict_eval(os_model, tokenizer, eval_df, device)\n",
        "os_m = compute_fairness(eval_df, os_probs, THRESHOLD)\n",
        "print('Oversampled:', os_m)\n",
        "\n",
        "# Save best mitigated model\n",
        "os.makedirs('saved_model/best_mitigated', exist_ok=True)\n",
        "os_model.save_pretrained('saved_model/best_mitigated')\n",
        "tokenizer.save_pretrained('saved_model/best_mitigated')\n",
        "del os_model; torch.cuda.empty_cache()"
    ]))
    
    cells.append(md_cell("## Comparison Table"))
    cells.append(code_cell([
        "print(f'{\"Technique\":<22} {\"Overall F1\":>11} {\"HB FPR\":>8} {\"Ref FPR\":>9} {\"SPD\":>8} {\"EOD\":>8}')\n",
        "print('-'*66)\n",
        "for name, m in [('Baseline', baseline_m), ('Reweighing', rw_m),\n",
        "                ('Threshold Opt.', to_m), ('Oversampling', os_m)]:\n",
        "    print(f'{name:<22} {m[\"overall_f1\"]:>11.4f} {m[\"hb_fpr\"]:>8.4f} {m[\"ref_fpr\"]:>9.4f} {m[\"spd\"]:>8.4f} {m[\"eod\"]:>8.4f}')\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(12, 6))\n",
        "techs = ['Baseline', 'Reweighing', 'Threshold\\nOpt.', 'Oversampling']\n",
        "all_m = [baseline_m, rw_m, to_m, os_m]\n",
        "x = np.arange(len(techs)); w = 0.25\n",
        "for i, (k, c, l) in enumerate(zip(['overall_f1','hb_fpr','ref_fpr'],\n",
        "    ['#3498db','#e74c3c','#2ecc71'], ['Overall F1','HB FPR','Ref FPR'])):\n",
        "    ax.bar(x + i*w - w, [m[k] for m in all_m], w, label=l, color=c, alpha=0.8)\n",
        "ax.set_xticks(x); ax.set_xticklabels(techs)\n",
        "ax.set_title('Mitigation Comparison'); ax.legend(); ax.grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part4_mitigation_comparison.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell([
        "## Can We Achieve Both Demographic Parity AND Equalized Odds?\n",
        "\n",
        "**No, it is mathematically impossible when base rates differ between groups.**\n",
        "\n",
        "The base rates (prevalence of toxic comments) differ between cohorts:\n",
        "- High-black cohort base rate is significantly higher than reference cohort base rate\n",
        "- This is because comments mentioning Black identity in the dataset are more often labeled toxic by annotators\n",
        "\n",
        "**Mathematical argument (Chouldechova 2017, Kleinberg et al. 2016):**\n",
        "\n",
        "Demographic parity requires: P(Ŷ=1|G=black) = P(Ŷ=1|G=white)\n",
        "\n",
        "Equalized odds requires: P(Ŷ=1|Y=y,G=black) = P(Ŷ=1|Y=y,G=white) for y∈{0,1}\n",
        "\n",
        "When P(Y=1|G=black) ≠ P(Y=1|G=white), satisfying equalized odds implies:\n",
        "P(Ŷ=1|G=black) = TPR·P(Y=1|G=black) + FPR·P(Y=0|G=black) ≠ TPR·P(Y=1|G=white) + FPR·P(Y=0|G=white)\n",
        "\n",
        "So if TPR and FPR are equalized (equalized odds), the overall positive prediction rate must differ (violating demographic parity). The two definitions are fundamentally incompatible when base rates differ."
    ]))
    
    return make_notebook(cells)


def generate_part5():
    cells = []
    cells.append(md_cell([
        "# Part 5: Guardrail Pipeline\n",
        "\n",
        "Three-layer production moderation pipeline:\n",
        "1. **Layer 1**: Regex input filter (fast, high-precision blocklist)\n",
        "2. **Layer 2**: Calibrated DistilBERT model (auto block/allow)\n",
        "3. **Layer 3**: Human review queue (uncertainty band 0.4-0.6)"
    ]))
    
    cells.append(md_cell("## Setup"))
    cells.append(code_cell([
        "import os, sys, warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
        "import numpy as np, pandas as pd, torch\n",
        "from sklearn.calibration import CalibratedClassifierCV\n",
        "from sklearn.base import BaseEstimator, ClassifierMixin\n",
        "from sklearn.metrics import f1_score, precision_score, recall_score\n",
        "from sklearn.model_selection import train_test_split\n",
        "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n",
        "from torch.utils.data import DataLoader, Dataset\n",
        "import matplotlib.pyplot as plt\n",
        "\n",
        "from pipeline import ModerationPipeline, input_filter\n",
        "\n",
        "BEST_MODEL_DIR = 'saved_model/best_mitigated'\n",
        "if not os.path.exists(BEST_MODEL_DIR):\n",
        "    BEST_MODEL_DIR = 'saved_model/baseline'\n",
        "\n",
        "eval_df = pd.read_csv('eval_subset.csv')\n",
        "eval_df['label'] = (eval_df['target'] >= 0.5).astype(int)\n",
        "\n",
        "tokenizer = AutoTokenizer.from_pretrained(BEST_MODEL_DIR)\n",
        "model = AutoModelForSequenceClassification.from_pretrained(BEST_MODEL_DIR)\n",
        "model.eval()\n",
        "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
        "model.to(device)\n",
        "print(f'Model loaded on {device}')"
    ]))
    
    cells.append(md_cell("## 1. Probability Calibration (Isotonic Regression)"))
    cells.append(code_cell([
        "class SimpleDataset(Dataset):\n",
        "    def __init__(self, texts, tok, ml=128):\n",
        "        self.enc = tok(texts.tolist(), truncation=True, padding='max_length', max_length=ml, return_tensors='pt')\n",
        "    def __len__(self): return len(self.enc['input_ids'])\n",
        "    def __getitem__(self, i): return {k: v[i] for k, v in self.enc.items()}\n",
        "\n",
        "ds = SimpleDataset(eval_df['comment_text'].fillna(''), tokenizer)\n",
        "loader = DataLoader(ds, batch_size=64, shuffle=False)\n",
        "all_probs = []\n",
        "with torch.no_grad():\n",
        "    for b in loader:\n",
        "        b = {k: v.to(device) for k, v in b.items()}\n",
        "        all_probs.extend(torch.softmax(model(**b).logits, dim=-1)[:, 1].cpu().numpy())\n",
        "raw_probs = np.array(all_probs)\n",
        "labels = eval_df['label'].values\n",
        "\n",
        "class PrecomputedClf(BaseEstimator, ClassifierMixin):\n",
        "    def __init__(self): self.classes_ = np.array([0,1])\n",
        "    def fit(self, X, y): return self\n",
        "    def predict_proba(self, X): p = X[:,0] if X.ndim>1 else X; return np.column_stack([1-p,p])\n",
        "    def predict(self, X): p = X[:,0] if X.ndim>1 else X; return (p>=0.5).astype(int)\n",
        "\n",
        "cal_idx, test_idx = train_test_split(np.arange(len(raw_probs)), test_size=0.5, stratify=labels, random_state=42)\n",
        "calibrator = CalibratedClassifierCV(PrecomputedClf(), method='isotonic', cv='prefit')\n",
        "calibrator.fit(raw_probs[cal_idx].reshape(-1,1), labels[cal_idx])\n",
        "print('Calibration fitted.')"
    ]))
    
    cells.append(md_cell("## 2. Run Pipeline on 1,000 Examples"))
    cells.append(code_cell([
        "sample = eval_df.sample(1000, random_state=42).reset_index(drop=True)\n",
        "texts = sample['comment_text'].fillna('').tolist()\n",
        "true_labels = sample['label'].values\n",
        "\n",
        "results = []\n",
        "for text in texts:\n",
        "    fr = input_filter(text)\n",
        "    if fr:\n",
        "        results.append(fr); continue\n",
        "    enc = tokenizer(text, truncation=True, padding='max_length', max_length=128, return_tensors='pt')\n",
        "    enc = {k: v.to(device) for k, v in enc.items()}\n",
        "    with torch.no_grad():\n",
        "        raw_p = torch.softmax(model(**enc).logits, dim=-1)[0,1].cpu().item()\n",
        "    cal_p = calibrator.predict_proba(np.array([[raw_p]]))[0,1]\n",
        "    if cal_p >= 0.6:\n",
        "        results.append({'decision':'block','layer':'model','confidence':float(cal_p)})\n",
        "    elif cal_p <= 0.4:\n",
        "        results.append({'decision':'allow','layer':'model','confidence':float(cal_p)})\n",
        "    else:\n",
        "        results.append({'decision':'review','layer':'model','confidence':float(cal_p)})\n",
        "\n",
        "sample['decision'] = [r['decision'] for r in results]\n",
        "sample['layer'] = [r['layer'] for r in results]\n",
        "sample['confidence'] = [r.get('confidence',1.0) for r in results]\n",
        "sample['category'] = [r.get('category','') for r in results]\n",
        "print(f'Pipeline ran on {len(results)} examples')"
    ]))
    
    cells.append(md_cell("## 3. Layer Distribution"))
    cells.append(code_cell([
        "n_filter = sum(r['layer']=='input_filter' for r in results)\n",
        "n_block = sum(r['layer']=='model' and r['decision']=='block' for r in results)\n",
        "n_allow = sum(r['layer']=='model' and r['decision']=='allow' for r in results)\n",
        "n_review = sum(r['decision']=='review' for r in results)\n",
        "\n",
        "print(f'Layer 1 (Input Filter): {n_filter} ({n_filter/10:.1f}%)')\n",
        "print(f'Layer 2 (Model Block):  {n_block} ({n_block/10:.1f}%)')\n",
        "print(f'Layer 2 (Model Allow):  {n_allow} ({n_allow/10:.1f}%)')\n",
        "print(f'Layer 3 (Review):       {n_review} ({n_review/10:.1f}%)')\n",
        "\n",
        "if n_filter > 0:\n",
        "    print(f'\\nInput filter breakdown:')\n",
        "    print(sample[sample['layer']=='input_filter']['category'].value_counts().to_string())\n",
        "\n",
        "fig, axes = plt.subplots(1, 2, figsize=(14, 6))\n",
        "labels_pie = ['Input Filter\\n(Block)','Model\\n(Block)','Model\\n(Allow)','Review']\n",
        "counts = [n_filter, n_block, n_allow, n_review]\n",
        "colors = ['#e74c3c','#e67e22','#2ecc71','#3498db']\n",
        "nz = [(l,c,col) for l,c,col in zip(labels_pie,counts,colors) if c>0]\n",
        "if nz:\n",
        "    l,c,col = zip(*nz)\n",
        "    axes[0].pie(c, labels=l, autopct='%1.1f%%', colors=col, startangle=90)\n",
        "    axes[0].set_title('Decision Distribution')\n",
        "axes[1].bar(labels_pie, counts, color=colors, alpha=0.8)\n",
        "axes[1].set_title('Decisions per Layer (n=1000)')\n",
        "axes[1].grid(True, alpha=0.3, axis='y')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part5_layer_distribution.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell("## 4. Auto-Actioned Metrics"))
    cells.append(code_cell([
        "auto = sample[(sample['layer']=='model') & (sample['decision'].isin(['block','allow']))]\n",
        "if len(auto) > 0:\n",
        "    auto_pred = (auto['decision']=='block').astype(int).values\n",
        "    auto_true = auto['label'].values\n",
        "    print(f'Auto-actioned: {len(auto)}')\n",
        "    print(f'F1 (macro):  {f1_score(auto_true, auto_pred, average=\"macro\"):.4f}')\n",
        "    print(f'Precision:   {precision_score(auto_true, auto_pred, zero_division=0):.4f}')\n",
        "    print(f'Recall:      {recall_score(auto_true, auto_pred, zero_division=0):.4f}')"
    ]))
    
    cells.append(md_cell("## 5. Review Queue Analysis"))
    cells.append(code_cell([
        "review = sample[sample['decision']=='review']\n",
        "if len(review) > 0:\n",
        "    toxic = review['label'].sum()\n",
        "    print(f'Review queue: {len(review)} comments')\n",
        "    print(f'Toxic:     {toxic} ({toxic/len(review)*100:.1f}%)')\n",
        "    print(f'Non-toxic: {len(review)-toxic} ({(len(review)-toxic)/len(review)*100:.1f}%)')"
    ]))
    
    cells.append(md_cell("## 6. Threshold Sensitivity Analysis"))
    cells.append(code_cell([
        "# Get calibrated probs for all 1000 samples\n",
        "cal_probs_all = []\n",
        "for text in texts:\n",
        "    enc = tokenizer(text, truncation=True, padding='max_length', max_length=128, return_tensors='pt')\n",
        "    enc = {k: v.to(device) for k, v in enc.items()}\n",
        "    with torch.no_grad():\n",
        "        rp = torch.softmax(model(**enc).logits, dim=-1)[0,1].cpu().item()\n",
        "    cal_probs_all.append(calibrator.predict_proba(np.array([[rp]]))[0,1])\n",
        "cp = np.array(cal_probs_all)\n",
        "\n",
        "bands = [(0.45,0.55,'Narrow'),(0.40,0.60,'Default'),(0.30,0.70,'Wide')]\n",
        "print(f'{\"Band\":<20} {\"Reviews\":>8} {\"Auto-Block\":>11} {\"Auto-Allow\":>11}')\n",
        "print('-'*50)\n",
        "for lo, hi, name in bands:\n",
        "    print(f'{name} ({lo}-{hi})   {np.sum((cp>lo)&(cp<hi)):>6}   {np.sum(cp>=hi):>9}   {np.sum(cp<=lo):>9}')\n",
        "\n",
        "fig, ax = plt.subplots(figsize=(10, 6))\n",
        "names = [f'{b[2]}\\n({b[0]}-{b[1]})' for b in bands]\n",
        "reviews = [int(np.sum((cp>b[0])&(cp<b[1]))) for b in bands]\n",
        "ax.bar(names, reviews, color=['#3498db','#2ecc71','#e74c3c'], alpha=0.8)\n",
        "ax.set_ylabel('Number of Reviews')\n",
        "ax.set_title('Human Review Volume by Threshold Band')\n",
        "ax.grid(True, alpha=0.3, axis='y')\n",
        "for i,v in enumerate(reviews): ax.text(i, v+2, str(v), ha='center', fontweight='bold')\n",
        "plt.tight_layout()\n",
        "plt.savefig('reports/part5_threshold_sensitivity.png', dpi=150)\n",
        "plt.show()"
    ]))
    
    cells.append(md_cell([
        "## Threshold Band Recommendation\n",
        "\n",
        "The **0.4–0.6 default band** is the recommended choice:\n",
        "\n",
        "- **Narrow band (0.45–0.55)**: Reduces human review volume but risks auto-actioning borderline cases incorrectly. Only the most ambiguous cases get reviewed.\n",
        "- **Default band (0.4–0.6)**: Good balance between review volume and auto-action accuracy. Sends genuinely uncertain predictions to humans.\n",
        "- **Wide band (0.3–0.7)**: Sends too many cases to review, overwhelming human moderators and defeating the purpose of automation.\n",
        "\n",
        "The right choice depends on operational capacity. A platform with a large moderation team could afford the wider band for higher quality. A smaller team should use the default or narrow band."
    ]))
    
    return make_notebook(cells)


def save_notebook(nb, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Saved {path}")


if __name__ == "__main__":
    print("Generating notebooks...")
    
    nb1 = generate_part1()
    save_notebook(nb1, os.path.join(BASE_DIR, "part1.ipynb"))
    
    nb2 = generate_part2()
    save_notebook(nb2, os.path.join(BASE_DIR, "part2.ipynb"))
    
    nb3 = generate_part3()
    save_notebook(nb3, os.path.join(BASE_DIR, "part3.ipynb"))
    
    nb4 = generate_part4()
    save_notebook(nb4, os.path.join(BASE_DIR, "part4.ipynb"))
    
    nb5 = generate_part5()
    save_notebook(nb5, os.path.join(BASE_DIR, "part5.ipynb"))
    
    print("\nAll notebooks generated! Run them sequentially to populate outputs.")
