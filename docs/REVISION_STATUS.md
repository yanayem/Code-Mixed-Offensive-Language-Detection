# Interim revision status (V22)

The revised experiments include three seeds (21, 42, 2026), seed-21 full training at length 256 for MuRIL and V7, no-TF-IDF fusion and auxiliary-loss controls. The V21 publication evidence reports the following macro-F1 percentages (mean ± sample SD):

| Model | Synthetic holdout | Natural OffMix-3L | Filtered official |
|---|---:|---:|---:|
| MuRIL | 81.44 ± 0.33 | 60.85 ± 2.17 | 89.71 ± 0.41 |
| V7 | 81.36 ± 0.09 | 49.13 ± 1.19 | 93.83 ± 0.13 |
| SIR-Gate | 82.12 ± 0.33 | 46.40 ± 2.13 | 94.23 ± 0.25 |

Source: V21 table_main_percent.csv. This is an interim summary, not a new experiment. External oracle thresholds are diagnostic only. High lexical gate weights do not establish causality. Human false-negative review, historical source equivalence, checkpoint forward equivalence, semantic overlap exclusion and figure review remain outstanding. Most executed notebook paths and result archives are now present; V15 notebook and exact V14 revision remain to be reconciled. Archive presence is not proof of content integrity.
