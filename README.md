# Current experimental evidence (interim V22)

Three-seed macro-F1 (percent, mean ± sample SD; seeds 21, 42, 2026):

| Model | Synthetic holdout | Natural OffMix-3L | Filtered official |
|---|---:|---:|---:|
| MuRIL | 81.44 ± 0.33 | 60.85 ± 2.17 | 89.71 ± 0.41 |
| V7 | 81.36 ± 0.09 | 49.13 ± 1.19 | 93.83 ± 0.13 |
| SIR-Gate | 82.12 ± 0.33 | 46.40 ± 2.13 | 94.23 ± 0.25 |

Source: [V21 publication table](results/publication_tables/table_main_percent.csv). MuRIL leads on natural OffMix-3L among these three models. Controls and length-256 comparisons are single-seed descriptive evidence. Gate weights do not establish causation. Historical source equivalence, semantic overlap exclusion, human review and forward equivalence remain pending.

See [execution order](docs/EXECUTION_ORDER.md), [supervisor tracker](docs/SUPERVISOR_REQUIREMENT_TRACKER.md), [checkpoint handling](docs/DATA_AND_CHECKPOINTS.md), [figure index](results/publication_figures/README.md) and [V21 archive](results/v21_publication_evidence.zip). The older tables and protocol descriptions below are historical, not the revised benchmark.

# Code-Mixed Offensive Language Detection in Bangla, English, and Hindi

*Research Paper Title*: **Beyond Gated Fusion: A Leakage-Aware Study of Synthetic-to-Natural Generalization in Trilingual Code-Mixed Offensive Language Detection**

---

### Contributors / Authors
- **[Arefa Rahman](https://github.com/ArefaRahmanApy)** (ID: 20245103017)
- **[Taspiya Jannat Prottasa](https://github.com/prottasajannat)** (ID: 20245103057)
- **[Md. Iftekher](https://github.com/iftekharifti02)** (ID: 20245103077)
- **[Yacin Arafat](https://github.com/yanayem)** (ID: 20245103160)

### Supervised By
- **Fateha Jannat Ayrin**  
  *Lecturer, Department of Computer Science and Engineering (CSE)*  
  *Bangladesh University of Business and Technology (BUBT)*

---

## Project Overview

Social media content in South Asian contexts frequently exhibits **code-mixing**—alternating between English (Latin script), Bengali, and Hindi (Devanagari script) within a single post or sentence. Detecting offensive content in such code-mixed environments presents unique NLP challenges, including non-standard orthography, multi-script mixing, informal Romanized transliterations (Banglish/Hinglish), and severe data leakage risks from user metadata and source augmentation.

This repository provides a comprehensive end-to-end benchmark for **Bangla-English-Hindi Code-Mixed Offensive Language Detection**, offering three primary research contributions:
1. **Overlap Audit & Leakage-Safe Partitioning Protocol**: Connected-component user/source grouping using Union-Find on shared source IDs and normalized text to reduce duplicate and metadata leakage risks across splits.
2. **Matched Model Comparisons**: Standalone classifiers (LinearSVC, MuRIL, XLM-R), conventional gated fusion, and an extended tri-branch architecture conditioned on Script proportions, pairwise Interactions, and Auxiliary Reliability entropy (SIR-Gate).
3. **Synthetic-to-Natural Generalization Audit**: External evaluation on 1,001 naturally written OffMix-3L social media posts assessing classification accuracy, source domain calibration, and dynamic gate weight allocation.

---

## Literature Review / Reviewed Papers

| Paper Title | Model(s) Used | Dataset Used | Key Results |
|---|---|---|---|
| **Mixed-Distil-BERT**<br>*(Raihan et al., 2024)* | Mixed-Distil-BERT, Tri-Distil-BERT | 3-Language (Bangla, English, Hindi) Code-Mixed Synthetic Dataset | Offensive Language Detection:<br>**Accuracy: 0.87**, **Weighted F1: 0.87** |
| **TB-OLID**<br>*(Raihan et al., 2023)* | fBERT, HateBERT, BERT, mBERT | TB-OLID (5,000 Transliterated & Code-Mixed Bangla Facebook Comments) | Offensive Language Identification:<br>**F1-Score: 0.72** *(fBERT & HateBERT)* |
| **EmoMix-3L**<br>*(Raihan et al., 2024)* | MuRIL, XLM-R, GPT-3.5 Turbo, BanglishBERT | EmoMix-3L (1,071 3-Language Code-Mixed Test Instances) & 100k Synthetic Training Set | Emotion Classification (Macro-F1):<br>**MuRIL: 0.54** |
| **OffMix-3L**<br>*(Goswami et al., 2023)*<br>*(Anchor Paper)* | BanglishBERT, mBERT, XLM-R | OffMix-3L (1,001 3-Language Code-Mixed Test Instances) & 100k Synthetic Training Set | Offensive Language Identification:<br>**OFF-Class F1: 0.68** *(BanglishBERT)* |
| **SentMix-3L**<br>*(Raihan et al., 2023)* | GPT-3.5 Turbo, XLM-R, BanglishBERT, mBERT | SentMix-3L (1,007 3-Language Code-Mixed Test Instances) & 100k Synthetic Training Set | Sentiment Analysis:<br>**Weighted F1-Score: 0.62** *(GPT-3.5 Turbo Zero-Shot)* |

---

## Dataset Overview

The primary dataset used in this research is available on Kaggle: **[Code-Mixed Offensive Bangla-English-Hindi Dataset](https://www.kaggle.com/datasets/mdnishatraihan/code-mixed-offensive-bangla-english-hindi)**.

The main dataset consists of **100,000 code-mixed social media posts** categorized into binary target labels:
- `NOT` : Not Offensive (~66.7%)
- `OFF` : Offensive (~33.3%)

### Split Summary

| Split | Rows | Target Label Ratio | Description |
|---|---:|---|---|
| **Train** | 60,000 | `NOT`: 40,018 (66.7%) · `OFF`: 19,982 (33.3%) | Primary training set with full metadata schema |
| **Dev** | 20,000 | `NOT`: 13,339 (66.7%) · `OFF`: 6,661 (33.3%) | Official dev split for model validation |
| **Test** | 20,000 | `NOT`: 13,340 (66.7%) · `OFF`: 6,660 (33.3%) | Benchmark evaluation set |
| **OffMix-3L** | 1,001 | `NOT`: 522 (52.1%) · `OFF`: 479 (47.9%) | External benchmark test set for cross-dataset generalization |
| **Total** | **101,001** | **Class Ratio ~ 2:1 (`NOT` : `OFF`)** | |

### Data Schema
- `id` (*float64*): Source / sample identifier (non-unique per row; variants/translations of the same post share IDs).
- `text` (*string*): Multilingual code-mixed text input (Bengali, Devanagari, Latin).
- `user` (*string*): User handle metadata (has high label association / identity-leakage risk).
- `state` (*string*): Categorical location metadata (`CT`, `DE`, `FL`, `NY`, `VA`).
- `time` (*string*): Timestamp string (`HH:MM:SS`).
- `label` (*string*): Target binary class (`OFF` or `NOT`).

---

## Data Quality & Leakage Audit Insights

1. **Missing Metadata Handling**:
   - ~20.67% of rows in train and test splits have missing metadata (`id`, `user`, `state`, `time`).
   - 100% of rows contain valid `text` and `label`. Missing metadata rows are **retained** because text is complete.
2. **Source Augmentation & Repeated IDs**:
   - `id` is non-unique; multiple rows represent paraphrases/translations of the same underlying text item.
   - Naive random row-based splitting causes severe data leakage across folds.
3. **User Metadata Identity Leakage**:
   - Certain `user` handles in training data are 100% associated with `OFF` or `NOT`.
   - Using `user` as a primary model feature leads to memorizing handles rather than learning text semantics.
4. **Multilingual Code-Mixing Distribution**:
   - ~99.98% of posts contain Latin script characters.
   - ~93.65% of posts contain Bengali script (`\u0980-\u09FF`).
   - ~94.13% of posts contain Devanagari/Hindi script (`\u0900-\u097F`).
   - ~90.67% contain `@USER` mentions; ~14.55% contain hashtags; ~14.34% contain URL placeholders.

---

## Multilingual Preprocessing Strategy

Traditional English NLP pipelines (English stopword removal, stemming, dropping non-ASCII characters) destroy code-mixed Bangla-English-Hindi text.

**Safe Preprocessing Protocol:**
- **Unicode NFKC Normalization**: Standardizes character representations across scripts.
- **Zero-Width Character Removal**: Strips formatting artifacts (`\u200B-\u200D`, `\uFEFF`).
- **Placeholder Standardization**: Standardizes `@USER` mentions and `URL` tokens without losing context.
- **Lowercasing & Whitespace Normalization**: Preserves script integrity while normalizing spacing.

---

## Leakage-Safe Evaluation Protocol

To prevent optimistic metric inflation caused by duplicate texts and repeated source IDs:
- **Connected-Component Grouped Validation**:
  - Rows sharing the same `user`, same `id`, or same normalized text are linked into connected groups via Union-Find.
  - Stratified Group K-Fold / Grouped Shuffle Split enforces zero group overlap between train and validation sets.

![Leakage-Safe Evaluation Protocol](./figures/02_protocol.png)

---

## Baseline Models & Benchmark Performance

### Machine Learning Baselines

| Model / Architecture | Features | Validation Strategy | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---:|---:|---:|
| Dummy Classifier | Most Frequent Class | Grouped Split | 67.78% | 40.40% | -- |
| Naive Bayes + BoW | Word (1-2 grams) | Grouped 5-Fold CV | 78.20% | 74.50% | -- |
| TF-IDF + Logistic Regression | Word (1-2) + Char (3-5) | Grouped 5-Fold CV | 78.26% | 75.63% | -- |
| TF-IDF + LinearSVC | Word (1-2) + Char (3-5) | Random Split *(Unsafe)* | 89.31% | 87.86% | 89.26% |
| **TF-IDF + LinearSVC** | **Word (1-2) + Char (3-5)** | **Grouped Split (Leakage-Safe)** | **80.26%** | **77.69%** | **80.07%** |
| TF-IDF + LinearSVC | Word (1-2) + Char (3-5) | Full-Train Test Evaluation | 91.81% | 90.72% | 91.78% |

> **Key Finding**: Random row splits inflate validation metrics (~89.3% vs ~80.3%) due to source ID and text overlap across splits. Grouped validation reduces measured overlap risk but does not guarantee absence of semantic leakage.

![Model Performance Comparison](./figures/04_model_comparison.png)

---

## Transformer & Hybrid Model Experiments

### SIR-Gate Concept Breakdown & Architecture
The **SIR-Gate** model is a **Script, Interaction, and Reliability Gated Tri-Branch Architecture** designed for multilingual code-mixed text:
- **S (Script Proportions)**: Character script density distributions across Bengali (`\u0980-\u09FF`), Devanagari/Hindi (`\u0900-\u097F`), Latin, and non-alphabetic tokens.
- **I (Pairwise Interactions)**: Element-wise feature cross-products ($p_m \odot p_x$, $p_m \odot p_t$, $p_x \odot p_t$) capturing representation interactions between MuRIL, XLM-R, and TF-IDF branches.
- **R (Auxiliary Reliability)**: Entropy-based confidence estimates ($1 + \sum q_j \log_2 q_j$) calculated from auxiliary classification heads attached to each branch to regulate dynamic gating.

![SIR-Gate Architecture](./figures/01_architecture.png)

### 1. Feature-Level Hybrids & Ensembles (`notebooks/preliminary_experiments/tfidf_svm_baseline.ipynb`)
Frozen embedding extraction using multilingual transformers under 5-Fold User-Grouped CV on 60,000 training rows:

| Model / Track | Feature Representation | Validation | Accuracy | Macro-F1 | Weighted-F1 | OFF-F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| **Late Fusion Ensemble** | Prob Average (MuRIL + XLM-R) | Grouped 5-Fold | **79.96%** | **76.88%** | **79.70%** | **68.45%** | **0.8489** |
| **Hybrid MuRIL-XLMR + MLP** | Feature Concatenation (1536-d) | Grouped 5-Fold | 78.87% | 75.95% | 78.75% | 67.57% | 0.8358 |
| MuRIL + MLP | `google/muril-base-cased` (768-d) | Grouped 5-Fold | 77.56% | 74.42% | 77.41% | 65.46% | 0.8163 |
| XLM-R + MLP | `FacebookAI/xlm-roberta-base` (768-d) | Grouped 5-Fold | 76.29% | 73.17% | 76.23% | 64.03% | 0.8087 |

### 2. Full End-to-End Fine-Tuning & Tri-Branch Gated Fusion (`notebooks/01_main_experiment.ipynb`)
End-to-end trainable transformer backbones with differential learning rates, script density features, and adaptive gated attention:

| Model / Architecture | Backbones / Features | Validation Strategy | Accuracy | Macro-F1 | OFF-F1 |
|---|---|---|---:|---:|---:|
| **SIR-Gate (Gated Tri-Branch)** | MuRIL + XLM-R + TF-IDF + Script Features | Leakage-Safe Holdout | **82.35%** | **80.43%** | **72.10%** |
| **no_script Ablation** | MuRIL + XLM-R + TF-IDF | Leakage-Safe Holdout | 82.28% | 80.46% | 72.15% |
| **no_reliability Ablation** | MuRIL + XLM-R + TF-IDF | Leakage-Safe Holdout | 82.02% | 80.26% | 71.80% |
| **no_interaction Ablation** | MuRIL + XLM-R + TF-IDF | Leakage-Safe Holdout | 81.98% | 79.97% | 71.45% |
| **V7 Gated Fusion** | MuRIL + XLM-R + TF-IDF | Leakage-Safe Holdout | 81.85% | 79.80% | 71.20% |
| Single MuRIL | `google/muril-base-cased` | Leakage-Safe Holdout | 81.10% | 78.90% | 70.05% |
| Single XLM-R | `FacebookAI/xlm-roberta-base` | Leakage-Safe Holdout | 79.05% | 76.25% | 66.80% |

![Adaptive Gate Weights](./figures/11_gate_weights.png)

### 3. Synthetic-to-Natural Generalization Benchmark (Internal vs Natural OffMix-3L)

| Model / Architecture | Internal Synthetic Holdout Macro-F1 | External Natural OffMix-3L Macro-F1 |
|---|---:|---:|
| **Standalone MuRIL** | 78.90% | **60.10%** |
| **Conventional Fusion (V7)** | 79.80% | **60.00%** |
| **LinearSVC Baseline** | 77.69% | 54.00% |
| **SIR-Gate (Gated Tri-Branch)** | **80.43%** | 47.30% |
| **SIR-Gate Ablations** | 79.97% – 80.46% | 45.60% – 51.30% |

> **Key Research Discovery**: While SIR-Gate achieves the highest score on synthetic internal holdout data (**80.43% Macro-F1**), standalone MuRIL (**60.10%**) and conventional fusion (**60.00%**) generalize significantly better on naturally written out-of-distribution OffMix-3L text. Dynamic gates allocate **69–70% of mean weight** to lexical TF-IDF n-gram features, which motivates a lexical-shortcut hypothesis but does not establish causation. Paired bootstrap testing confirms no statistically significant advantage for SIR-Gate over conventional fusion on internal synthetic data ($\Delta = -0.003$, 95% CI $[-0.012, 0.006]$).

### 4. Hyperparameters & Training Settings (SIR-Gate)
- **Model Backbones**: `google/muril-base-cased` (placed on `cuda:0`) and `FacebookAI/xlm-roberta-base` (placed on `cuda:1`).
- **Differential Learning Rates**: `LR_ENCODER = 2e-5`, `LR_TFIDF = 5e-4`, `LR_FUSION = 1e-3` with AdamW optimizer (`weight_decay = 0.01`).
- **Loss Function**: Class-balanced Focal Loss ($\gamma = 2.0$) with auxiliary loss supervision ($0.2 \times \sum \text{focal\_loss}(\text{aux}_j)$).
- **Batch Size & Accumulation**: Micro batch size = 4, Gradient accumulation steps = 4 (Effective batch size = 16).
- **Sequence Length**: `MAX_LENGTH = 96`.
- **TF-IDF Projections**: Word (1-2 grams, 60k max features) + Char (3-5 grams, 80k max features) projected to 192 dimensions.
- **Hardware & Calibration**: Dual Kaggle Tesla T4 GPUs with Automatic Mixed Precision (AMP), temperature scaling, and validation-optimized thresholding.

---

## Repository Structure

```text
.
├── notebooks/                                  # Primary research & validation notebooks
│   ├── 00_dataset_audit.ipynb                  # Dataset EDA, missingness matrix, duplicate & leakage audits
│   ├── 01_main_experiment.ipynb                # Primary SIR-Gate model, baselines, ablations & OffMix-3L evaluation
│   ├── 02_technical_revision.ipynb             # Three-seed V21 revision & multi-seed replication
│   ├── 03_generate_figures.ipynb               # Figure generation pipeline for paper visual assets
│   ├── 04_diagnostic_analysis.ipynb            # Error diagnostics, gate behavior & calibration analysis
│   ├── 05_robustness_controls.ipynb            # Control experiments & seed robustness checks
│   ├── 06_cpu_verification.ipynb               # CPU execution & environment cross-verification
│   ├── 07_final_evidence_consolidation.ipynb   # Multi-seed evidence consolidation & metric verification
│   ├── 08_remaining_seed_checkpoint.ipynb      # Remaining seed evaluation & checkpoint validation
│   ├── 09_final_reproducibility_verification.ipynb # Final end-to-end reproducibility verification
│   ├── 10_final_scientific_validation.ipynb    # Final scientific validation & statistical tests
│   ├── 11_full_length256_training.ipynb       # Length-256 sequence length sensitivity training
│   ├── 12_final_reproducibility_audit.ipynb    # Full repository reproducibility & artifact audit
│   ├── 13_final_publication_evidence.ipynb     # Final publication evidence & table generation
│   ├── 14_final_supervisor_handover.ipynb     # Final supervisor handover & summary report
│   ├── 15_human_fn_review_v23.ipynb           # Human false-negative qualitative audit (V23)
│   └── preliminary_experiments/                # Exploratory baselines and early phase iterations
│       ├── classical_ml_baselines.ipynb        # Initial ML baseline models & preprocessing checks
│       ├── gated_fusion_cross_validation.ipynb # 5-Fold User-Grouped CV with frozen embeddings
│       └── leakage_aware_tfidf_svm_v6_1.ipynb  # TF-IDF LinearSVC grouped validation baseline
├── figures/                                    # Publication-ready figures and visual documentation
│   ├── README.md                               # Detailed visual documentation for all paper figures
│   ├── 01_architecture.png                     # SIR-Gate Gated Tri-Branch architecture diagram
│   ├── 02_protocol.png                         # Connected-component leakage-safe evaluation protocol
│   ├── 03_class_distribution.png              # Class distribution across internal splits
│   ├── 04_model_comparison.png                 # Macro-F1 comparison across all model variants
│   ├── 05_ablation.png                         # Component ablation performance comparison
│   ├── 06_calibration.png                      # Temperature scaling & decision threshold calibration
│   ├── 07_train_loss.png                       # Training loss curves over epochs
│   ├── 08_val_macro_f1.png                     # Validation Macro-F1 curves over epochs
│   ├── 09_pr_outer.png / 09_pr_external.png    # Precision-Recall curves (Holdout / OffMix-3L)
│   ├── 09_roc_outer.png / 09_roc_external.png  # ROC curves (Holdout / OffMix-3L)
│   ├── 10_cm_SIR_outer.png                     # Confusion matrices for SIR-Gate, V7, MuRIL
│   ├── 11_gate_weights.png                     # Softmax branch gate weight distributions
│   ├── 12_bootstrap.png                        # Paired bootstrap confidence intervals
│   ├── 13_efficiency.png                       # GPU execution time vs Macro-F1 efficiency trade-off
│   ├── 14_off_recall.png                       # Minority class (OFF) recall comparison
│   └── 15_generalization_gap.png               # Internal holdout vs external OffMix-3L generalization gap
├── results/                                    # Exported model outputs, metrics & evaluation zips
│   └── main_experiment_outputs.zip             # Main experiment model evaluation checkpoints & metrics
├── splits/                                     # Grouped train/val/test split partition metadata
├── requirements.txt                            # Python dependencies for full reproducibility
├── .gitignore                                  # Git ignore rules for checkpoints, cache, and datasets
└── README.md                                   # Main repository overview documentation
```

For complete visual documentation and individual figure descriptions, see [Paper Figures Documentation](./figures/README.md).

---

## Notebook Execution Order & Reproducibility Guide

To reproduce the study results from scratch, execute notebooks in the following sequence:

1. **`notebooks/00_dataset_audit.ipynb`**:
   - Performs Kaggle dataset missingness analysis, duplicate text detection, Union-Find source grouping, and script proportion profiling.
2. **`notebooks/01_main_experiment.ipynb`**:
   - Runs the main SIR-Gate tri-branch architecture fine-tuning, single-backbone baselines (MuRIL, XLM-R), component ablations (`no_script`, `no_reliability`, `no_interaction`), threshold calibration, and external OffMix-3L generalization audit.
3. **`notebooks/02_technical_revision.ipynb` – `notebooks/07_final_evidence_consolidation.ipynb`**:
   - Multi-seed V21 revision experiments, control baselines, and figure generation.
4. **`notebooks/08_remaining_seed_checkpoint.ipynb` – `notebooks/15_human_fn_review_v23.ipynb`**:
   - Scientific validation, length-256 sensitivity experiments, end-to-end reproducibility audits, publication evidence, supervisor handover reports, and human qualitative FN analysis.
5. **`notebooks/preliminary_experiments/`**:
   - Contains preliminary explorations (`classical_ml_baselines.ipynb`, `gated_fusion_cross_validation.ipynb`, `leakage_aware_tfidf_svm_v6_1.ipynb`).

---

## Usage & Replication Guide

### Environment Setup & Installation

Clone the repository and install dependencies in your Python environment (see the recorded environment in requirements.txt):

```bash
git clone https://github.com/yanayem/Code-Mixed-Offensive-Language-Detection.git
cd Code-Mixed-Offensive-Language-Detection

# Install required Python packages from requirements.txt
pip install -r requirements.txt
```

---

## License

This project is licensed under the [MIT License](LICENSE).
