# Data and checkpoint handling
Original dataset: https://www.kaggle.com/datasets/mdnishatraihan/code-mixed-offensive-bangla-english-hindi
Use frozen V10 split assignments and source-only calibration. OffMix-3L is external diagnostic evaluation, not a tuning set.
Checkpoint evidence: V18 integrity checks and V20.1 strict CPU loading for V19 MuRIL/V7. Strict loading does not prove forward equivalence.
Kaggle artifact locations reported by the experiment team:
- V16: https://www.kaggle.com/code/yeasinarafatnayem/08-remaining-seed-checkpoint (seed 2026 MuRIL/V7/SIR).
- V19: https://www.kaggle.com/datasets/yeasinarafatnayem/v19-full-length256-outputs (seed 21 MuRIL/V7).
These links and current access have not been independently verified here. Consult checkpoint integrity tables in V18/V20 archives for recorded hashes; do not treat partial data.pkl as a complete checkpoint.
Do not redistribute raw comments, reviewer templates, private annotations, credentials or weights without permission. Existing V23 and other archives require privacy review before public release. Exact group separation does not establish semantic overlap exclusion.
