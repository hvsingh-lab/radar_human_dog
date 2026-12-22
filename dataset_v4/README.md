# Radar Human vs Dog V4 temporal experiment

V4 is isolated from Baseline V1, Dataset V2, and Dataset V3. It uses only the 11 existing V2 JSON copies and the verified 97-row V2 feature table. No recordings are generated or changed.

Run from the project root:

```bash
.venv/bin/python dataset_v4/scripts/extract_temporal_features.py
.venv/bin/python dataset_v4/scripts/evaluate_v4.py
```

The extractor creates 45 measured XYZ/point-count temporal summaries aligned with the V2 windows, plus `combined_features.csv` (105 columns). It uses frame number and timestamp for continuity checks only. It does not use the other four point tuple values, tracker fields, Doppler, or fabricated velocity.

The evaluator compares original V2 60 features, 45 temporal-only features, and 105 combined features using the same 11 leave-one-recording-out folds. It also evaluates fold-local Extra Trees Top 30 feature selection shared by Extra Trees and SVM. Outputs include `metrics.csv`, `evaluation.json`, `per_recording_results.csv`, `fold_results.csv`, `predictions.csv`, `feature_importance.csv`, and `runtime_results.csv`. It saves 12 separate full-data research artifacts in `models/`; their metadata states they are trained on all 97 windows and are not independent validation models.

See `temporal_feature_report.md`, `model_evaluation_report.md`, and `session_bias_report.md`. The class-specific sessions remain confounded, so no V4 score establishes unseen-session generalization.

Model artifacts were produced with the project `.venv` (Python 3.15.2, NumPy 2.5.5, scikit-learn 1.10.0). Use that environment to load the `.joblib` files; scikit-learn pickle files are version-sensitive.
