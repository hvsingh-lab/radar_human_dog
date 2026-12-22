# V5 integrity audit

## Data and leakage checks

- Input counts verified: 11 recordings (4 Human, 7 Dog), 97 aligned windows (40 Human, 57 Dog). Feature dimensions verified: V2 original 60, V4 temporal 45, combined 105.
- Each of the 12 representation/model configurations has exactly 97 out-of-fold predictions and all 11 recording IDs.
- All 132 fold rows record 10 training recordings and one held-out recording; every held-out ID is absent from the training ID list. No recording crosses train/test.
- Each representation uses its complete predefined feature set. No supervised feature selection or parameter tuning is performed. Extra Trees impurity importance fits outer-training rows only. Permutation importance uses a different inner-held-out recording chosen from the outer-training pool; the outer test recording is excluded.
- Metadata columns (recording ID, label, filename, and frame indexes) are excluded from numeric feature matrices. V2/V4 alignment is verified.
- Pooled accuracy, precision, recall, F1, confusion matrices, and fold mean/SD were independently recomputed from `predictions.csv` and `fold_results.csv`; all match `model_comparison.csv` to numeric precision.

## Protected-file hash comparison

Before and after manifests each contain 96 protected files. Changed, added, or missing protected paths: **0**. The changed-path list is empty. The manifests are `integrity_hashes_before.json` and `integrity_hashes_after.json`.

Only files inside `dataset_v5/` were created or modified by this experiment. No models were created.
