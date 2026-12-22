# Dataset V5 reliability and explainability audit

V5 is a read-only analysis of existing files. It uses only V2’s verified 97-window, 60-feature table and V4’s 45 temporal features. It creates no recordings or trained model artifacts and writes all outputs under `dataset_v5/`.

Run with the project environment from the repository root:

```bash
.venv/bin/python dataset_v5/run_v5.py
.venv/bin/python dataset_v5/verify_v5.py
```

The fixed comparison uses 11 leave-one-recording-out folds for Extra Trees (300 trees), Random Forest (300 trees), RBF SVM (C=1), and Logistic Regression (alpha=1, equivalent to C=1). No model parameters are tuned. Each defined representation is used in full; no feature selection is performed. Extra Trees importance is fitted on outer-fold training recordings. Permutation importance uses an inner-held-out recording drawn only from the outer training pool, so the outer test recording is never used for feature importance.

`model_comparison.csv` reports pooled out-of-fold metrics and mean/SD of accuracy across the 11 held-out recordings. `fold_results.csv`, `per_recording_analysis.csv`, and `predictions.csv` retain recording-level evidence. `feature_importance.csv` and `feature_correlation.csv` support the explainability review. `integrity_hashes_before.json` and `integrity_hashes_after.json` cover the protected existing project files.

High scores remain limited by perfect session/class confounding: all Human recordings are from one session and all Dog recordings from another. The evaluation is recording-held-out, not session-held-out.
