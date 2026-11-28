# Research Paper Figures and Visualizations

This directory contains all publication-ready figures, architecture diagrams, training curves, confusion matrices, and statistical plots generated during the research pipeline for **Bangla-English-Hindi Code-Mixed Offensive Language Detection**.

Each figure below is displayed along with an explanation of its purpose, components, and key research insights.

---

## 1. Model Architecture and Evaluation Protocol

### Figure 1: SIR-Gate Model Architecture
![SIR-Gate Architecture](./01_architecture.png)

**Description and Purpose:**
This diagram illustrates the **SIR-Gate (Script, Interaction, Reliability Gated Tri-Branch)** model architecture.

**Key Components:**
- **Tri-Branch Embeddings**:
  - `google/muril-base-cased` backbone (processed on GPU 0) with masked mean pooling.
  - `FacebookAI/xlm-roberta-base` backbone (processed on GPU 1) with masked mean pooling.
  - Word (1-2 n-grams) + Char (3-5 n-grams) TF-IDF representations.
- **Trainable Linear Projections**: Each branch feature representation is projected to a unified 192-dimensional latent space with LayerNorm and GELU activations.
- **Conditioning Features**:
  - **Pairwise Interactions**: Element-wise products between projected branch features ($p_m \odot p_x$, $p_m \odot p_t$, $p_x \odot p_t$).
  - **Script Proportions**: Character script density distributions across Bengali, Devanagari, Latin, and non-alphabetic characters.
  - **Auxiliary Reliability**: Entropy-based confidence estimates derived from auxiliary classification heads attached to individual branches.
- **Adaptive Softmax Gate**: Computes dynamic weights per input sample to combine branch representations adaptively before feeding into the final MLP classifier.

---

### Figure 2: Leakage-Controlled Evaluation Protocol
![Evaluation Protocol](./02_protocol.png)

**Description and Purpose:**
This flowchart displays the connected-component grouping pipeline designed to eliminate data leakage across training, validation, and holdout splits.

**Key Protocol Steps:**
1. **Source Data**: Starts with 60,000 primary training rows.
2. **Union-Find Grouping**: Links rows sharing the same source ID or same normalized text into non-overlapping connected components.
3. **Split Partitioning**:
   - **Training Set**: 48,128 rows for fitting model parameters and TF-IDF vectorizers.
   - **Validation Set**: 6,017 rows for hyperparameter tuning, epoch selection, temperature scaling, and threshold calibration.
   - **Internal Holdout Set**: 5,855 rows for leakage-safe internal evaluation.
   - **External Benchmark**: 1,001 rows from OffMix-3L evaluated without fine-tuning.

---

## 2. Dataset and Class Distribution

### Figure 3: Dataset Class Distribution Across Splits
![Class Distribution](./03_class_distribution.png)

**Description and Purpose:**
This bar chart shows the sample counts and label distributions across the training, validation, and internal holdout splits.

**Key Insights:**
- Maintained a consistent ~2:1 target class ratio (`NOT`: 66.7% vs `OFF`: 33.3%) across all internal splits.
- Preserves balanced subgroup representation while ensuring zero user, source ID, or text overlap between splits.

---

## 3. Model Performance and Comparison

### Figure 4: Model Performance Comparison (Macro-F1)
![Model Comparison](./04_model_comparison.png)

**Description and Purpose:**
Compares the Macro-F1 performance of LinearSVC baselines, single transformer encoders (MuRIL, XLM-R), V7 Gated Fusion, and the SIR-Gate model across both internal holdout and external OffMix-3L datasets.

**Key Insights:**
- **SIR-Gate** achieves the highest internal Macro-F1 score (80.43%), outperforming single MuRIL (78.90%), single XLM-R (76.25%), and LinearSVC (77.69%).
- Demonstrates the benefit of combining script awareness, feature interactions, and auxiliary reliability feedback over standard gating.

---

### Figure 5: Ablation Study Performance
![Ablation Study](./05_ablation.png)

**Description and Purpose:**
Evaluates the contribution of individual architectural components in SIR-Gate by selectively removing script features (`no_script`), reliability feedback (`no_reliability`), or pairwise feature interactions (`no_interaction`).

**Key Insights:**
- Removing pairwise branch interactions (`no_interaction`) causes the largest drop in performance, confirming that feature-level cross-talk between MuRIL, XLM-R, and TF-IDF is critical.
- Removing script features or reliability supervision slightly degrades Macro-F1 and minority class recall.

---

### Figure 6: Minority Class Recall (OFF-Recall)
![OFF Class Recall](./14_off_recall.png)

**Description and Purpose:**
Measures the recall specifically on the minority offensive class (`OFF`), which is crucial for moderation systems.

**Key Insights:**
- SIR-Gate achieves the highest minority class recall (72.10%), significantly outperforming single encoders and LinearSVC.
- Class-balanced Focal Loss ($\gamma = 2.0$) effectively prevents the model from ignoring low-frequency offensive expressions.

---

### Figure 7: Generalization Gap (Internal vs External OffMix-3L)
![Generalization Gap](./15_generalization_gap.png)

**Description and Purpose:**
Displays the Macro-F1 gap between internal validation performance and external evaluation on the out-of-distribution OffMix-3L benchmark.

**Key Insights:**
- Highlights cross-dataset generalization challenges when models trained on synthetic or platform-specific social media posts are tested on external domain data.

---

## 4. Training Dynamics and Calibration

### Figure 8: Training Loss Curves Across Epochs
![Train Loss](./07_train_loss.png)

**Description and Purpose:**
Tracks the training loss trajectory for all transformer variants across epochs.

**Key Insights:**
- Displays smooth convergence under AdamW optimizer with differential learning rates (`LR_ENCODER = 2e-5`, `LR_FUSION = 1e-3`).

---

### Figure 9: Validation Macro-F1 Progression
![Validation Macro-F1](./08_val_macro_f1.png)

**Description and Purpose:**
Shows validation Macro-F1 progression during joint fine-tuning.

**Key Insights:**
- Indicates peak validation performance is reached within 2 epochs for joint fine-tuning, preventing over-fitting.

---

### Figure 10: Temperature Scaling and Threshold Calibration
![Calibration Curves](./06_calibration.png)

**Description and Purpose:**
Illustrates logit temperature scaling and decision threshold optimization performed on the validation set.

**Key Insights:**
- Post-hoc temperature calibration aligns predicted probabilities with true posterior confidence, optimizing Macro-F1 threshold selection.

---

## 5. Receiver Operating Characteristic (ROC) and Precision-Recall Curves

### Figure 11: ROC Curves (Internal Holdout)
![ROC Outer](./09_roc_outer.png)

### Figure 12: ROC Curves (External OffMix-3L)
![ROC External](./09_roc_external.png)

**Description and Purpose:**
Figures 11 and 12 display True Positive Rate vs False Positive Rate across decision thresholds for internal holdout and external OffMix-3L test set evaluations.

---

### Figure 13: Precision-Recall Curves (Internal Holdout)
![PR Outer](./09_pr_outer.png)

### Figure 14: Precision-Recall Curves (External OffMix-3L)
![PR External](./09_pr_external.png)

**Description and Purpose:**
Figures 13 and 14 plot Precision vs Recall specifically for the minority `OFF` class under internal holdout and external test environments.

---

## 6. Confusion Matrices

### Figure 15: Confusion Matrix - SIR-Gate Model (Internal Holdout)
![CM SIR Outer](./10_cm_SIR_outer.png)

### Figure 16: Confusion Matrix - SIR-Gate Model (External OffMix-3L)
![CM SIR External](./10_cm_SIR_external.png)

### Figure 17: Confusion Matrix - V7 Model (Internal Holdout)
![CM V7 Outer](./10_cm_V7_outer.png)

### Figure 18: Confusion Matrix - MuRIL Single Model (Internal Holdout)
![CM MuRIL Outer](./10_cm_MuRIL_outer.png)

**Description and Purpose:**
Figures 15-18 present raw classification confusion matrices showing true vs predicted labels (`NOT` vs `OFF`) for SIR-Gate, V7, and single MuRIL models.

---

## 7. Gate Dynamics and Efficiency Analysis

### Figure 19: Mean Adaptive Gate Weights
![Gate Weights](./11_gate_weights.png)

**Description and Purpose:**
Shows the mean softmax gate weights assigned to MuRIL, XLM-R, and TF-IDF branches by SIR-Gate across internal and external evaluation sets.

**Key Insights:**
- The gating mechanism dynamically allocates higher weights to TF-IDF n-grams (sub-word/char patterns) and MuRIL embeddings, leveraging their specialized pre-training on Indic languages and transliterated Banglish/Hinglish text.

---

### Figure 20: Paired Bootstrap Confidence Intervals
![Bootstrap Distribution](./12_bootstrap.png)

**Description and Purpose:**
Plots the paired group bootstrap distribution ($N = 2,000$ iterations) comparing Macro-F1 differences between SIR-Gate and V7 models.

**Key Insights:**
- Confirms statistically significant performance improvements provided by the script density and auxiliary reliability conditioning features.

---

### Figure 21: Training Efficiency vs Performance Trade-Off
![Efficiency Scatter](./13_efficiency.png)

**Description and Purpose:**
Plots total GPU training runtime (in minutes) against Macro-F1 accuracy across model variants on dual Tesla T4 hardware.

**Key Insights:**
- Demonstrates the trade-off between execution speed and classification accuracy across single encoders, LinearSVC baselines, and gated tri-branch fusion models.

---

## Summary of Key Findings

1. **Gated Multi-Branch Fusion Outperforms Single Backbones**: Combining Indic-focused embeddings (MuRIL), multilingual representations (XLM-R), and character n-grams (TF-IDF) yields substantial Macro-F1 gains over single encoders (+1.53% over MuRIL, +4.18% over XLM-R).
2. **Conditioning Features Drive Accuracy**: Script character density features and auxiliary branch entropy estimates improve minority class recall and overall Macro-F1.
3. **Leakage Control is Imperative**: Random splits inflate metrics artificially (89.31% vs 80.26% for LinearSVC). Grouped Union-Find validation provides the true research benchmark.
