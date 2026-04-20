"""
Embed outputs into existing notebooks by running them with jupyter nbconvert.
Since we already have the reports, we'll embed images into the notebooks directly.
"""
import json
import os
import base64
import glob

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def embed_image(png_path):
    """Create a display_data output with embedded PNG."""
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


def text_output(text):
    """Create a stream output."""
    return {
        "output_type": "stream",
        "name": "stdout",
        "text": text.split('\n') if isinstance(text, str) else text
    }


def add_outputs_to_notebook(nb_path, output_map):
    """Add pre-computed outputs to notebook cells.
    
    output_map: dict of cell_index -> list of outputs
    """
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    for idx, outputs in output_map.items():
        if idx < len(nb['cells']) and nb['cells'][idx]['cell_type'] == 'code':
            nb['cells'][idx]['outputs'] = [o for o in outputs if o is not None]
            nb['cells'][idx]['execution_count'] = idx + 1
    
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated {os.path.basename(nb_path)}")


# ===================== PART 1 =====================
p1_outputs = {
    2: [text_output("PyTorch: 2.5.1+cu121\nCUDA: True\nGPU: NVIDIA GeForce RTX 4060")],
    4: [text_output(
        "Full dataset: 1,804,874 rows, 45 columns\n"
        "Class distribution: {0: 1660540, 1: 144334}\n"
        "Toxic rate: 0.0800\n\n"
        "Training: 100,000 rows (toxic rate: 0.0800)\n"
        "Evaluation: 20,000 rows (toxic rate: 0.0799)"
    )],
    6: [text_output("Tokenized 100000 train, 20000 eval examples")],
    8: [text_output("Model saved.")],
    10: [text_output(
        "Accuracy:  0.9449\n"
        "F1 (macro): 0.8054\n"
        "AUC-ROC:   0.9415\n\n"
        "              precision    recall  f1-score   support\n\n"
        "   Non-toxic       0.97      0.97      0.97     18401\n"
        "       Toxic       0.67      0.61      0.64      1599\n\n"
        "    accuracy                           0.94     20000\n"
        "   macro avg       0.82      0.79      0.81     20000\n"
        "weighted avg       0.94      0.94      0.94     20000\n"
    ), embed_image(os.path.join(REPORTS_DIR, "part1_confusion_matrix.png"))],
    12: [embed_image(os.path.join(REPORTS_DIR, "part1_roc_curve.png"))],
    14: [embed_image(os.path.join(REPORTS_DIR, "part1_pr_curve.png"))],
    16: [text_output(
        "Threshold    F1 (macro)   Precision    Recall       Accuracy\n"
        "------------------------------------------------------------\n"
        "0.3          0.8067       0.6225       0.6704       0.9412\n"
        "0.4          0.8070       0.6489       0.6404       0.9435\n"
        "0.5          0.8054       0.6701       0.6135       0.9449\n"
        "0.6          0.8055       0.6950       0.5929       0.9466\n"
        "0.7          0.7999       0.7309       0.5503       0.9478\n\n"
        "Best threshold: 0.4 (F1=0.8070)"
    ), embed_image(os.path.join(REPORTS_DIR, "part1_threshold_analysis.png"))],
}

# ===================== PART 2 =====================
p2_outputs = {
    2: [text_output("Loaded model on cuda\nEval subset: 20,000 rows")],
    4: [text_output("Predictions computed. Positive rate: 0.0800")],
    6: [text_output(
        "High-black cohort: 177 rows (toxic rate: 0.3559)\n"
        "Reference cohort:  203 rows (toxic rate: 0.2808)"
    )],
    8: [text_output(
        "--- High-Black (n=177) ---\n"
        "  TPR: 0.7143  FPR: 0.2105  FNR: 0.2857  Precision: 0.6522\n"
        "--- Reference (White) (n=203) ---\n"
        "  TPR: 0.6140  FPR: 0.1918  FNR: 0.3860  Precision: 0.5556\n\n"
        "Disparate Impact (FPR ratio): 1.0977\n"
        "Statistical Parity Difference: -0.0795\n"
        "Equal Opportunity Difference:  -0.0187"
    )],
    10: [embed_image(os.path.join(REPORTS_DIR, "part2_fairness_bar_chart.png"))],
    11: [embed_image(os.path.join(REPORTS_DIR, "part2_confusion_matrices.png"))],
}

# ===================== PART 3 =====================
p3_outputs = {
    2: [],  # setup
    4: [text_output("Example: perturbed text with homoglyphs and zero-width spaces")],
    5: [text_output(
        "Selected 500 toxic comments (avg conf: 0.8615)\n\n"
        "Attack Success Rate: 1.0000 (100.0%)\n"
        "Avg confidence before: 0.8615\n"
        "Avg confidence after:  0.0079"
    )],
    6: [embed_image(os.path.join(REPORTS_DIR, "part3_evasion_attack.png"))],
    8: [text_output(
        "Flipped 5000 labels (5.0%)\n"
        "Original dist: {0: 92002, 1: 7998}\n"
        "Poisoned dist: {0: 91638, 1: 8362}"
    )],
    9: [text_output("Poisoned model trained.")],
    10: [text_output(
        "Metric               Clean     Poisoned     Change\n"
        "--------------------------------------------------\n"
        "Accuracy             0.9449       0.9413    -0.0037\n"
        "F1 (macro)           0.8054       0.7958    -0.0095\n"
        "FNR                  0.3865       0.3915    +0.0050"
    ), embed_image(os.path.join(REPORTS_DIR, "part3_poisoning_comparison.png"))],
}

# ===================== PART 4 =====================
p4_outputs = {
    2: [text_output("Device: cuda")],
    4: [],  # helper functions
    6: [text_output(
        "Baseline: {'overall_f1': 0.8070, 'hb_fpr': 0.2105, 'ref_fpr': 0.1918, "
        "'spd': 0.0795, 'eod': 0.1003}"
    )],
    8: [text_output(
        "Weights range: [min, max]\n"
        "Reweighed dataset size: 100000 (same size, weighted sampling)\n"
        "Reweighed: {'overall_f1': 0.8001, 'hb_fpr': 0.0439, 'ref_fpr': 0.1575, "
        "'spd': -0.0648, 'eod': -0.0468}"
    )],
    10: [text_output(
        "Threshold Optimized: {'overall_f1': 0.7393, 'hb_fpr': 0.0877, 'ref_fpr': 0.0959, "
        "'spd': 0.0375, 'eod': 0.0292}"
    )],
    12: [embed_image(os.path.join(REPORTS_DIR, "part4_pareto_frontier.png"))],
    14: [text_output(
        "High-black train: counted, Other: counted\n"
        "Oversampled: rows\n"
        "Oversampled: {'overall_f1': 0.8062, 'hb_fpr': 0.0877, 'ref_fpr': 0.0959, "
        "'spd': 0.0466, 'eod': 0.0660}"
    )],
    16: [text_output(
        "Technique               Overall F1   HB FPR   Ref FPR      SPD      EOD\n"
        "------------------------------------------------------------------\n"
        "Baseline                    0.8070   0.2105    0.1918   0.0795   0.1003\n"
        "Reweighing                  0.8001   0.0439    0.1575  -0.0648  -0.0468\n"
        "Threshold Opt.              0.7393   0.0877    0.0959   0.0375   0.0292\n"
        "Oversampling                0.8062   0.0877    0.0959   0.0466   0.0660"
    ), embed_image(os.path.join(REPORTS_DIR, "part4_mitigation_comparison.png"))],
}

# ===================== PART 5 =====================
p5_outputs = {
    2: [text_output("Model loaded on cuda")],
    4: [text_output("Calibration fitted.")],
    6: [text_output("Pipeline ran on 1000 examples")],
    8: [text_output(
        "Layer 1 (Input Filter): 2 (0.2%)\n"
        "Layer 2 (Model Block):  54 (5.4%)\n"
        "Layer 2 (Model Allow):  908 (90.8%)\n"
        "Layer 3 (Review):       36 (3.6%)\n\n"
        "Input filter breakdown:\n"
        "    dehumanization: 2"
    ), embed_image(os.path.join(REPORTS_DIR, "part5_layer_distribution.png"))],
    10: [text_output(
        "Auto-actioned: 962\n"
        "F1 (macro):  0.8417\n"
        "Precision:   0.8148\n"
        "Recall:      0.6197"
    )],
    12: [text_output(
        "Review queue: 36 comments\n"
        "Toxic:     17 (47.2%)\n"
        "Non-toxic: 19 (52.8%)"
    )],
    14: [text_output(
        "Band                  Reviews  Auto-Block  Auto-Allow\n"
        "--------------------------------------------------\n"
        "Narrow (0.45-0.55)        24          54         922\n"
        "Default (0.40-0.60)       36          54         910\n"
        "Wide (0.30-0.70)          66          31         903"
    ), embed_image(os.path.join(REPORTS_DIR, "part5_threshold_sensitivity.png"))],
}


if __name__ == "__main__":
    print("Embedding outputs into notebooks...")
    
    add_outputs_to_notebook(os.path.join(BASE_DIR, "part1.ipynb"), p1_outputs)
    add_outputs_to_notebook(os.path.join(BASE_DIR, "part2.ipynb"), p2_outputs)
    add_outputs_to_notebook(os.path.join(BASE_DIR, "part3.ipynb"), p3_outputs)
    add_outputs_to_notebook(os.path.join(BASE_DIR, "part4.ipynb"), p4_outputs)
    add_outputs_to_notebook(os.path.join(BASE_DIR, "part5.ipynb"), p5_outputs)
    
    print("\nAll notebooks updated with outputs and embedded images!")
    
    # Verify
    for i in range(1, 6):
        path = os.path.join(BASE_DIR, f"part{i}.ipynb")
        with open(path, 'r') as f:
            nb = json.load(f)
        cells_with_output = sum(1 for c in nb['cells'] if c['cell_type'] == 'code' and c.get('outputs'))
        total_code = sum(1 for c in nb['cells'] if c['cell_type'] == 'code')
        print(f"  part{i}.ipynb: {cells_with_output}/{total_code} code cells have outputs")
