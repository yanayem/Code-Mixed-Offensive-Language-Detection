# Execution order (interim V22)
Run in Kaggle with frozen V10 split artifacts. Use matching dataset inputs and inspect configuration cells before execution.
1. 00_dataset_audit.ipynb — source audit.
2. 01_main_experiment.ipynb — V10 GPU.
3. 02_technical_revision.ipynb — V11 GPU, V10.
4. 04_diagnostic_analysis.ipynb — V12 CPU, V10/V11.
5. 05_robustness_seed21.ipynb and 05_robustness_seed42.ipynb; 05-robustness-controls.ipynb — GPU, V10/V11/V12.
6. V14 CPU verification — exact executed revision to reconcile.
7. V15 consolidation — original notebook still missing; results/v15_consolidation.zip.
8. 08-remaining-seed-checkpoint.ipynb — V16 GPU seed 2026.
9. 09-final-reproducibility-verification(1).ipynb — V17.1 CPU, three seeds.
10. 10-final-scientific-validation(1).ipynb — V18 CPU, prior evidence and checkpoints.
11. 11-full-length256-training(1).ipynb — V19 GPU, V10 frozen split, seed 21.
12. 12-final-reproducibility-audit(1).ipynb — V20.1 CPU, V13 seed21, V19, V17.1.
13. 13-final-publication-evidence.ipynb — V21 CPU, V20.1 and V17.1.
14. 14-final-supervisor-handover.ipynb — V22 CPU, V21, V14D, V18, V10, V11.
15. 15-human-fn-review-v23.ipynb — V23 CPU, V22; private human review, pending.
All paths are under notebooks/. Historical notebooks and result archives must be matched by protocol and hashes, not filenames alone. Use source-validation thresholds; external oracle thresholds are diagnostic only.
