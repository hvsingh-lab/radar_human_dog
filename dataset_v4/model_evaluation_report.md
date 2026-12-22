# V4 model evaluation

Evaluation uses the same 11 leave-one-recording-out folds as V2/V3. All windows from one recording are held out together. For `top30`, an Extra Trees ranker is fit on the other 10 training recordings separately for each representation/fold; its selected features are shared by Extra Trees and SVM. The held-out recording is not used for feature selection. The `all` setting uses the complete representation, in original column order. Metrics pool one out-of-fold prediction per accepted window (40 Human, 57 Dog).

## Full feature representations

| Representation | Model | Features | Accuracy | Human precision / recall / F1 | Dog precision / recall / F1 | Confusion matrix (actual rows Human, Dog) |
|---|---|---:|---:|---|---|---|
| Original V2 | Extra Trees | 60 | 0.9897 | 0.9756 / 1.0000 / 0.9877 | 1.0000 / 0.9825 / 0.9912 | `[[40,0],[1,56]]` |
| Original V2 | SVM | 60 | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |
| Temporal only | Extra Trees | 45 | 0.9691 | 1.0000 / 0.9250 / 0.9610 | 0.9500 / 1.0000 / 0.9744 | `[[37,3],[0,57]]` |
| Temporal only | SVM | 45 | 0.9794 | 1.0000 / 0.9500 / 0.9744 | 0.9661 / 1.0000 / 0.9828 | `[[38,2],[0,57]]` |
| Original + temporal | Extra Trees | 105 | 0.9897 | 1.0000 / 0.9750 / 0.9873 | 0.9828 / 1.0000 / 0.9913 | `[[39,1],[0,57]]` |
| Original + temporal | SVM | 105 | 0.9897 | 1.0000 / 0.9750 / 0.9873 | 0.9828 / 1.0000 / 0.9913 | `[[39,1],[0,57]]` |

## Fold-selected Top 30 results

| Representation | Model | Accuracy | Human P/R/F1 | Dog P/R/F1 | Confusion matrix |
|---|---|---:|---|---|---|
| Original V2 | Extra Trees | 0.9691 | 0.9512 / 0.9750 / 0.9630 | 0.9821 / 0.9649 / 0.9735 | `[[39,1],[2,55]]` |
| Original V2 | SVM | 0.9897 | 0.9756 / 1.0000 / 0.9877 | 1.0000 / 0.9825 / 0.9912 | `[[40,0],[1,56]]` |
| Temporal only | Extra Trees | 0.9794 | 1.0000 / 0.9500 / 0.9744 | 0.9661 / 1.0000 / 0.9828 | `[[38,2],[0,57]]` |
| Temporal only | SVM | 0.9794 | 1.0000 / 0.9500 / 0.9744 | 0.9661 / 1.0000 / 0.9828 | `[[38,2],[0,57]]` |
| Original + temporal | Extra Trees | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |
| Original + temporal | SVM | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |

All exact metrics are in `metrics.csv` and `evaluation.json`; all per-recording fold results are in `per_recording_results.csv`. Window-level predictions and confidence are in `predictions.csv`. Extra Trees confidence is maximum tree-vote probability; SVM confidence is absolute decision margin and is not calibrated. In the full combined representation, the only errors are Human windows in `human_replay_65` (one error for each model). In the temporal-only full results, Extra Trees misses three Human windows and SVM misses two, all in the Human class; per-recording details are in the CSV.

## Feature importance

`feature_importance.csv` reports mean and SD of Extra Trees impurity importance over the 11 training folds and how often a feature enters the fold’s Top 30. Combined-model top features include existing `window_median_y_p90` and `window_median_range_p90`, plus temporal `centroid_y_temporal_p90_minus_p10`, `centroid_y_temporal_sd`, `point_count_mean`, `centroid_step_y_sd`, and `centroid_step_magnitude_mean`. The ranking shows that temporal features receive importance, but several top features are correlated and the score gain is not evidence of independent biological signal.

## Computational cost

`runtime_results.csv` records per-fold selector fit, model fit, prediction, and their sum. On this run, mean measured per-fold total was approximately 0.56 s for full Extra Trees and 0.006 s for full SVM; Top 30 was approximately 1.04 s for Extra Trees and 0.50 s for SVM because fold-local Extra Trees selection is included in both per-model Top 30 pipeline timings. The selector is shared when both models are evaluated together, so summing those configuration totals counts selector work twice. Exact wall time for the complete evaluator, including all-data artifacts, is recorded in `evaluation.json`. Times depend on hardware/software and are not algorithmic guarantees.

The 12 saved `.joblib` files under `models/` are experimental artifacts fit on all 97 existing windows (full and Top 30 variants for each representation/model). Top 30 artifacts use a ranker fitted on all available data. They are not the held-out fold models and are not independently validated deployment models. Artifact metadata records Python 3.15.2, NumPy 2.5.5, and scikit-learn 1.10.0 from the `.venv` that created them; load them with that environment for compatibility.

## Limitation

The original and V3 reports establish that all Human recordings belong to one session and all Dog recordings to another. Holding out a recording still leaves recordings from the same class-specific session in training. Temporal-only features and the combined Top 30 condition therefore do not test unseen-session generalization. Combined Top 30 reaching 1.0000 is an observed result on these sessions and must not be presented as proof of improvement beyond the dataset.
