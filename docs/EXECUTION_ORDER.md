# Execution order

Use Kaggle with the original source dataset and the frozen V10 artifacts. Notebook paths retain the existing repository naming for stages 00–04.

1. `00_dataset_audit.ipynb` — source audit.
2. `01_main_experiment.ipynb` — V10 GPU.
3. `02-technical-revision.ipynb` — V11 GPU, V10 input.
4. `04-diagnostic-analysis.ipynb` — V12 CPU, V10 and V11 inputs.
5. `05_robustness_seed21.ipynb`, `05_robustness_seed42.ipynb`, `05_robustness_seed2026.ipynb` — separate GPU sessions, V10/V11/V12 inputs.
6. `06_cpu_verification.ipynb` — V10/V11/V12 inputs.
7. `07_false_negative_analysis.ipynb` — V10/V12; private reviewer outputs.
8. `08_lexical_cue_verification.ipynb` — original data, V10/V12 and private preliminary annotations.
9. `09_reproducibility_audit.ipynb` — V10 and available V13 archives; rerun after remaining experiments.
10. Controls, final verification and final figure regeneration remain pending.

The notebooks use Kaggle paths; attach the matching datasets or adjust configuration cells. `requirements/v13.txt` records the observed V13 training pins, not a complete environment lock. The existing root requirements file is unchanged.
