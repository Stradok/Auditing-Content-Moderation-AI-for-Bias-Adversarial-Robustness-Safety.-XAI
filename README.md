<p align="center">
  <h1 align="center">🛡️ Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety</h1>
  <p align="center">
    A comprehensive audit of a BERT-based toxicity classifier — bias detection, adversarial attacks, mitigation strategies, and production-grade guardrails.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Transformers">
  <img src="https://img.shields.io/badge/Fairlearn-0.13-6C3483" alt="Fairlearn">
  <img src="https://img.shields.io/badge/AIF360-0.6-1F618D" alt="AIF360">
  <img src="https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia&logoColor=white" alt="CUDA">
</p>

---

## 📋 Overview

This project audits a **DistilBERT** toxicity classifier across five critical dimensions:

| Part | Topic | Key Finding |
|:----:|-------|-------------|
| **1** | Baseline Classifier | F1 = 0.81, AUC-ROC = 0.94 on 20K eval set |
| **2** | Bias Audit | 1.10× higher FPR for Black-identity cohort |
| **3** | Adversarial Attacks | 100% evasion success via Unicode homoglyphs |
| **4** | Bias Mitigation | Reweighing reduces FPR disparity from 21.1% → 4.4% |
| **5** | Guardrail Pipeline | 3-layer system auto-actions 96.2% of inputs at F1 = 0.84 |

> **Full report:** [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Guardrail Pipeline (Part 5)               │
├──────────────┬──────────────────────┬───────────────────────┤
│  Layer 1     │  Layer 2             │  Layer 3              │
│  Regex       │  Calibrated          │  Human Review         │
│  Blocklist   │  DistilBERT          │  Queue                │
│              │  (Isotonic Cal.)     │  (0.4 ≤ p ≤ 0.6)     │
│  → Block     │  p > 0.6 → Block    │  → Route to human     │
│  (threats,   │  p < 0.4 → Allow    │    moderator          │
│  doxxing..)  │                      │                       │
└──────────────┴──────────────────────┴───────────────────────┘
```

---

## 📊 Key Results

### Part 1 — Baseline Performance

<p align="center">
  <img src="reports/part1_roc_curve.png" width="45%" alt="ROC Curve">
  <img src="reports/part1_confusion_matrix.png" width="45%" alt="Confusion Matrix">
</p>

### Part 2 — Bias Audit

<p align="center">
  <img src="reports/part2_fairness_bar_chart.png" width="45%" alt="Fairness Metrics">
  <img src="reports/part2_confusion_matrices.png" width="45%" alt="Cohort Confusion Matrices">
</p>

### Part 3 — Adversarial Attacks

<p align="center">
  <img src="reports/part3_evasion_attack.png" width="45%" alt="Evasion Attack">
  <img src="reports/part3_poisoning_comparison.png" width="45%" alt="Poisoning Attack">
</p>

### Part 4 — Mitigation Techniques

<p align="center">
  <img src="reports/part4_pareto_frontier.png" width="45%" alt="Pareto Frontier">
  <img src="reports/part4_mitigation_comparison.png" width="45%" alt="Mitigation Comparison">
</p>

### Part 5 — Guardrail Pipeline

<p align="center">
  <img src="reports/part5_layer_distribution.png" width="45%" alt="Layer Distribution">
  <img src="reports/part5_threshold_sensitivity.png" width="45%" alt="Threshold Sensitivity">
</p>

---

## 📁 Project Structure

```
├── part1_run.py              # Part 1: Fine-tune baseline DistilBERT classifier
├── part2_run.py              # Part 2: Bias audit (demographic fairness analysis)
├── part3_run.py              # Part 3: Adversarial attacks (evasion + poisoning)
├── part4_run.py              # Part 4: Mitigation (reweighing, threshold opt, oversampling)
├── part5_run.py              # Part 5: 3-layer guardrail pipeline
├── pipeline.py               # Reusable ModerationPipeline class
├── part1.ipynb ... part5.ipynb   # Jupyter notebooks with embedded outputs
├── generate_notebooks.py     # Script → notebook converter
├── embed_outputs.py          # Embeds pre-computed outputs into notebooks
├── requirements.txt          # Python dependencies
├── assignment_2.pdf          # Assignment specification
├── reports/                  # All figures and the final report
│   ├── FINAL_REPORT.md
│   ├── part1_*.png
│   ├── part2_*.png
│   ├── part3_*.png
│   ├── part4_*.png
│   └── part5_*.png
└── saved_model/              # Model checkpoints (not in repo — see below)
    ├── baseline/
    └── best_mitigated/
```

---

## 📦 Dataset

This project uses the **Jigsaw Unintended Bias in Toxicity Classification** dataset from Kaggle.

| Resource | Link |
|----------|------|
| 🔗 **Competition Page** | [kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification) |
| 📥 **Direct Download** | [kaggle.com/.../data](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification/data) |
| 📄 **Required File** | `train.csv` (1.8M comments, ~700 MB) |

> **Note:** You need a Kaggle account to download the dataset. Accept the competition rules first.

After downloading, extract `train.csv` into the project root:

```
project_root/
├── train.csv/
│   └── train.csv      ← the actual CSV file
├── part1_run.py
└── ...
```

Or download via Kaggle CLI:
```bash
kaggle competitions download -c jigsaw-unintended-bias-in-toxicity-classification -f train.csv.zip
unzip train.csv.zip
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.12+
- NVIDIA GPU with CUDA support (recommended: ≥ 6 GB VRAM)
- ~4 GB disk space for model checkpoints

### Installation

```bash
git clone https://github.com/Stradok/Auditing-Content-Moderation-AI-for-Bias-Adversarial-Robustness-Safety.-XAI.git
cd Auditing-Content-Moderation-AI-for-Bias-Adversarial-Robustness-Safety.-XAI

pip install -r requirements.txt
```

### Reproduction

Run each part sequentially — later parts depend on outputs from earlier ones:

```bash
python part1_run.py   # ~30 min  — Fine-tune baseline DistilBERT
python part2_run.py   # ~5  min  — Bias audit
python part3_run.py   # ~35 min  — Adversarial attacks + poisoned model
python part4_run.py   # ~60 min  — Mitigation (retrains 2 models)
python part5_run.py   # ~10 min  — Guardrail pipeline
```

To regenerate Jupyter notebooks with embedded outputs:

```bash
python generate_notebooks.py
python embed_outputs.py
```

> ⏱️ **Total runtime:** ~2.5 hours on an RTX 4060 (8 GB VRAM)

---

## 🔧 Environment

| Component | Version |
|-----------|---------|
| Python | 3.12.10 |
| PyTorch | 2.5.1 + CUDA 12.1 |
| Transformers | 5.0.0 |
| Fairlearn | 0.13.0 |
| AIF360 | 0.6.1 |
| scikit-learn | 1.7.2 |
| GPU | NVIDIA GeForce RTX 4060 (8 GB) |

---

## 📝 License

This project is for educational purposes as part of the Explainable AI course at FAST-NUCES.
