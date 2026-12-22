# Radar Human vs Dog V3 experiments

V3 reads the existing `../dataset_v2/features.csv` and does not alter V2, Baseline V1, raw recordings, or existing model files. It uses the same 97 windows, 60 features, and leave-one-recording-out folds.

Run from the project root:

```bash
.venv/bin/python dataset_v3/run_v3.py
```

Top 30/20/10 feature sets are selected using Extra Trees importance fitted on each fold’s training recordings only. The same fold-selected features are used for both Extra Trees and SVM. The all-60 condition retains V2 feature column order. The script writes all outputs inside `dataset_v3/`.

## Outputs

- `feature_importance.csv`: fold-training Extra Trees impurity importance and held-out permutation importance (three repeats per feature/fold), variance, class means, and top-k inclusion frequency.
- `feature_correlation.csv`: all 1,770 pairwise Pearson correlations.
- `recording_feature_summary.csv`: descriptive per-recording feature distributions.
- `feature_analysis_report.md`: importance, redundancy, and variance findings.
- `subset_results.csv`: Extra Trees/SVM metrics for all 60, fold-selected Top 30/20/10, and point-count/coordinate-axis/range ablations.
- `selected_features_by_fold.csv`: exact training-only selections.
- `fold_results.csv` and `predictions.csv`: per-recording fold outcomes, per-window errors, and model-specific confidence values (SVM margins are uncalibrated).
- `observed_window_change_summary.csv` and `prediction_stability.csv`: natural adjacent-window changes and prediction flips.
- `model_evaluation_report.md`, `robustness_report.md`, and `session_bias_report.md`: interpretation and limitations.

No artificial point-cloud transformations were used. The two class-specific sessions remain confounded, so recording-level holdout does not measure unseen-session generalization. See the reports for detailed limits.
