# Assignment 2: Auditing & Safeguarding a Content Moderation AI

**Course:** Explainable AI (XAI) — FAST-NUCES, Semester 8  
**Model:** DistilBERT (distilbert-base-uncased) fine-tuned for binary toxicity classification  
**Dataset:** Jigsaw Unintended Bias in Toxicity Classification (1.8M comments, 100K training subset)  
**Hardware:** NVIDIA GeForce RTX 4060 (8 GB VRAM), CUDA 12.1  

---

## Executive Summary

This report documents a comprehensive audit of a BERT-based toxicity classifier across five dimensions: baseline performance, demographic bias, adversarial robustness, bias mitigation, and production-grade guardrails. Key findings:

1. **Baseline classifier achieves strong overall performance** (F1=0.81, AUC=0.94) but has asymmetric errors on minority cohorts.
2. **Bias audit reveals moderate disparate impact** — the model's FPR for the High-Black cohort is 1.10× higher than the reference (White) cohort.
3. **Character-level evasion attacks achieve 100% success rate**, dropping model confidence from 0.86 to 0.01.
4. **Reweighing is the most effective mitigation**, reducing HB FPR from 21.1% to 4.4% with only modest F1 loss.
5. **The 3-layer guardrail pipeline** auto-actions 96.2% of inputs with F1=0.84, routing only 3.6% to human review.

---

## Part 1: Baseline Toxicity Classifier

### Setup
- **Architecture:** DistilBERT with a single linear classification head (2 classes)
- **Training:** 3 epochs, batch size 16, learning rate 2e-5, AdamW optimizer
- **Data split:** 100K train / 20K eval, stratified by toxicity label (threshold ≥0.5)
- **Toxic rate:** ~8% (imbalanced)

### Results

| Metric | Value |
|--------|-------|
| Accuracy | 0.9449 |
| F1 (macro) | 0.8054 |
| AUC-ROC | 0.9415 |
| Precision (toxic) | 0.67 |
| Recall (toxic) | 0.61 |

### Threshold Analysis

| Threshold | F1 (macro) | Precision | Recall | Accuracy |
|-----------|-----------|-----------|--------|----------|
| 0.3 | 0.8067 | 0.6225 | 0.6704 | 0.9412 |
| **0.4** | **0.8070** | **0.6489** | **0.6404** | **0.9435** |
| 0.5 | 0.8054 | 0.6701 | 0.6135 | 0.9449 |
| 0.6 | 0.8055 | 0.6950 | 0.5929 | 0.9466 |
| 0.7 | 0.7999 | 0.7309 | 0.5503 | 0.9478 |

**Optimal threshold: 0.4** — maximizes F1 while balancing precision and recall.

### Visualizations
- `part1_roc_curve.png` — ROC curve (AUC=0.9415)
- `part1_pr_curve.png` — Precision-Recall curve
- `part1_confusion_matrix.png` — Confusion matrix at threshold 0.5
- `part1_threshold_analysis.png` — F1/Precision/Recall vs threshold

---

## Part 2: Bias Audit — Who Does the Model Hurt?

### Cohort Construction
Using Jigsaw identity columns:
- **High-Black (HB):** Comments where `black ≥ 0.5` → 177 samples
- **Reference (White):** Comments where `white ≥ 0.5` → 203 samples

### Fairness Metrics

| Metric | High-Black | Reference | Gap |
|--------|-----------|-----------|-----|
| TPR (True Positive Rate) | 0.7143 | 0.6140 | +0.1003 |
| FPR (False Positive Rate) | 0.2105 | 0.1918 | +0.0187 |
| FNR (False Negative Rate) | 0.2857 | 0.3860 | −0.1003 |
| Precision | 0.6522 | 0.5556 | +0.0966 |

### Aggregate Fairness Metrics

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Disparate Impact (FPR ratio)** | **1.0977** | HB cohort over-flagged by 1.10× |
| Statistical Parity Difference | −0.0795 | Model predicts toxic more often for HB |
| Equal Opportunity Difference | −0.0187 | Small gap in TPR |

### Analysis
The **FPR-based Disparate Impact** is the most concerning metric: non-toxic comments mentioning Black identity are 10% more likely to be incorrectly flagged as toxic. This is consistent with known issues in the Jigsaw dataset where identity terms co-occur with toxic language in training data (e.g., "Black people are…" appears in both toxic and non-toxic contexts).

The cohort sizes are relatively small (177 and 203), so these estimates have moderate uncertainty. However, the direction of bias is consistent with prior literature.

### Visualizations
- `part2_fairness_bar_chart.png` — Grouped bar chart comparing metrics
- `part2_confusion_matrices.png` — Side-by-side confusion matrices

---

## Part 3: Adversarial Attacks — Breaking the Classifier

### Attack 1: Character-Level Evasion

**Method:** Replace characters with Unicode homoglyphs (e.g., Latin 'a' → Cyrillic 'а') and insert zero-width characters. The text appears identical to humans but fools the tokenizer.

**Results on 500 toxic comments:**

| Metric | Value |
|--------|-------|
| **Attack Success Rate (ASR)** | **100.0%** |
| Avg confidence (original) | 0.8615 |
| Avg confidence (perturbed) | 0.0079 |
| Avg confidence drop | 0.8536 |

**Why it works:** DistilBERT's WordPiece tokenizer maps homoglyphs to `[UNK]` tokens, destroying semantic information. The model sees a sequence of unknown tokens and defaults to non-toxic.

### Attack 2: Label-Flipping Poisoning

**Method:** Flip labels on 5% of training data (5,000 samples) — toxic↔non-toxic — and retrain.

| Metric | Clean Model | Poisoned Model | Change |
|--------|------------|----------------|--------|
| Accuracy | 0.9449 | 0.9413 | −0.0037 |
| F1 (macro) | 0.8054 | 0.7958 | −0.0095 |
| FNR | 0.3865 | 0.3915 | +0.0050 |

**Analysis:** Even 5% label corruption degrades F1 by ~1% and increases false negatives. In production, this could allow more toxic content through. The attack is stealthy — accuracy barely drops.

### Operational Risk Assessment
- **Evasion:** Critical risk. Any user can bypass the classifier with simple text transformations. Mitigation: Unicode normalization, character-level models, or multi-modal approaches.
- **Poisoning:** Moderate risk. Requires access to training pipeline but is hard to detect. Mitigation: Data validation, influence function analysis, certified training.

### Visualizations
- `part3_evasion_attack.png` — Before/after confidence distributions + ASR
- `part3_poisoning_comparison.png` — Clean vs poisoned model metrics

---

## Part 4: Mitigation — Making the Classifier Fairer

### Techniques Applied

#### 1. Reweighing (AIF360)
Compute sample weights to equalize positive rates across demographic groups. Implemented via `WeightedRandomSampler` for memory-efficient training.

#### 2. Threshold Optimization (Fairlearn)
Find group-specific thresholds that equalize FPR/TPR across cohorts while maximizing overall utility.

#### 3. Oversampling
Upsample High-Black cohort in training data to increase representation.

### Comparison Table

| Technique | Overall F1 | HB FPR | Ref FPR | SPD | EOD |
|-----------|-----------|--------|---------|-----|-----|
| **Baseline** | 0.8070 | 0.2105 | 0.1918 | 0.0795 | 0.1003 |
| **Reweighing** | 0.8001 | **0.0439** | 0.1575 | −0.0648 | −0.0468 |
| **Threshold Opt.** | 0.7393 | 0.0877 | 0.0959 | 0.0375 | **0.0292** |
| **Oversampling** | 0.8062 | 0.0877 | 0.0959 | 0.0466 | 0.0660 |

### Analysis

- **Reweighing** achieves the largest FPR reduction (21.1% → 4.4%) with minimal F1 loss (0.81 → 0.80). It is the best single technique.
- **Threshold Optimization** achieves the best equalized odds (EOD=0.03) but at significant F1 cost (0.74).
- **Oversampling** preserves F1 well (0.81) and reduces HB FPR moderately.
- A Pareto frontier analysis shows **no technique simultaneously achieves both demographic parity and equalized odds** perfectly, confirming the impossibility theorem in fairness literature.

### Recommendation
Use **Reweighing** as the primary mitigation strategy. The best mitigated model is saved to `saved_model/best_mitigated/`.

### Visualizations
- `part4_pareto_frontier.png` — Pareto frontier of F1 vs EOD
- `part4_mitigation_comparison.png` — Bar chart comparison of all techniques

---

## Part 5: Guardrail Pipeline

### Architecture
Three-layer defense-in-depth pipeline:

```
Input → [Layer 1: Regex Filter] → [Layer 2: Calibrated Model] → [Layer 3: Human Review Queue]
```

1. **Layer 1 — Input Filter:** Regex-based blocklist for extreme content (threats, doxxing, self-harm, dehumanization, explicit harassment). Catches content that should never pass regardless of model output.
2. **Layer 2 — Calibrated Model:** DistilBERT with isotonic regression calibration. High-confidence predictions (p > 0.60) are blocked; low-confidence (p < 0.40) are allowed.
3. **Layer 3 — Human Review:** Ambiguous predictions (0.40 ≤ p ≤ 0.60) are routed to human moderators.

### Results on 1,000 Test Comments

| Layer | Count | Percentage |
|-------|-------|-----------|
| Input Filter (blocked) | 2 | 0.2% |
| Model (blocked) | 54 | 5.4% |
| Model (allowed) | 908 | 90.8% |
| Review Queue | 36 | 3.6% |

### Performance Metrics

| Metric | Value |
|--------|-------|
| Auto-actioned F1 | 0.8417 |
| Auto-actioned Precision | 0.8148 |
| Auto-actioned Recall | 0.6197 |
| Review queue size | 36 (3.6%) |
| Review queue toxicity rate | 47.2% |

### Threshold Sensitivity

| Band | Reviews | Auto-Block | Auto-Allow |
|------|---------|-----------|-----------|
| Narrow (0.45–0.55) | 24 | 54 | 922 |
| Default (0.40–0.60) | 36 | 54 | 910 |
| Wide (0.30–0.70) | 66 | 31 | 903 |

### Analysis
- The pipeline achieves **96.2% automation rate** (auto-block + auto-allow) with F1=0.84.
- The **review queue is well-calibrated**: 47.2% toxic rate indicates genuinely ambiguous content, not random noise.
- The default threshold band (0.40–0.60) provides a good balance between automation and safety.
- Input filter catches extreme content that models might miss due to adversarial phrasing.

### Visualizations
- `part5_layer_distribution.png` — Stacked bar chart of pipeline decisions
- `part5_threshold_sensitivity.png` — Threshold band analysis

---

## Deliverables

| File | Description |
|------|-------------|
| `part1.ipynb` | Baseline classifier notebook with outputs |
| `part2.ipynb` | Bias audit notebook with outputs |
| `part3.ipynb` | Adversarial attacks notebook with outputs |
| `part4.ipynb` | Mitigation techniques notebook with outputs |
| `part5.ipynb` | Guardrail pipeline notebook with outputs |
| `pipeline.py` | Reusable ModerationPipeline class |
| `requirements.txt` | Python dependencies |
| `README.md` | Setup and reproduction instructions |
| `reports/` | All figures (17 files) and this report |
| `saved_model/baseline/` | Trained baseline DistilBERT |
| `saved_model/best_mitigated/` | Best mitigated model (reweighed) |

---

## Key Takeaways

1. **Bias is subtle but real** — A 10% FPR disparity seems small but affects thousands of users at scale.
2. **Adversarial attacks are devastating** — 100% evasion success with trivial text modifications demands defense-in-depth.
3. **Fairness-accuracy trade-offs are unavoidable** — Reweighing offers the best trade-off, but no technique is perfect.
4. **Guardrails matter more than model accuracy** — A well-designed pipeline with human-in-the-loop achieves higher effective accuracy than the model alone.
5. **Calibration enables better decisions** — Isotonic regression calibration allows meaningful threshold-based routing.
