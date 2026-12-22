# V3 feature analysis

Feature ranks and importances are descriptive summaries over the existing V2 windows. Fold-level Extra Trees importance is averaged across the 11 training folds. Permutation importance is the accuracy decrease after permuting one feature within each held-out recording (3 repeats per feature/fold); it is noisy because each held-out recording has only 6–10 windows and the repeat count is small. The held-out permutation values are for analysis only and are not used to select features. Top-k evaluation uses training-fold importance only.

Rows: 97 windows, 60 features, 11 recordings. Feature groups: point_count=3, range=12, xyz=45.

Near-zero variance (variance < 1e-12): 0 features.

Highly correlated pairs (absolute Pearson correlation >= 0.95): 5. Correlations are descriptive and use all 97 rows; this full-data diagnostic does not feed model selection. Pairs are in `feature_correlation.csv`.

## Highest mean fold-training Extra Trees importance

| Rank | Feature | Group | Mean importance | SD | Top-10 folds | Top-30 folds | Mean held-out permutation accuracy drop |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `window_median_range_p90` | range | 0.07987 | 0.00393 | 11/11 | 11/11 | -0.01515 |
| 2 | `window_median_y_p90` | xyz | 0.07740 | 0.00433 | 11/11 | 11/11 | -0.00505 |
| 3 | `window_median_point_count` | point_count | 0.07354 | 0.01190 | 11/11 | 11/11 | 0.00303 |
| 4 | `window_median_y_median` | xyz | 0.04661 | 0.00492 | 11/11 | 11/11 | 0.00000 |
| 5 | `window_p90_minus_p10_z_p90` | xyz | 0.04610 | 0.00526 | 11/11 | 11/11 | 0.00303 |
| 6 | `window_p90_minus_p10_range_median` | range | 0.04045 | 0.00422 | 10/11 | 11/11 | -0.01515 |
| 7 | `window_median_z_median` | xyz | 0.03592 | 0.00591 | 7/11 | 11/11 | 0.00909 |
| 8 | `window_p90_minus_p10_y_median` | xyz | 0.03359 | 0.00473 | 9/11 | 11/11 | 0.00303 |
| 9 | `window_p90_minus_p10_range_p90` | range | 0.03277 | 0.00712 | 6/11 | 11/11 | 0.00000 |
| 10 | `window_median_y_robust_extent` | xyz | 0.03219 | 0.00515 | 7/11 | 11/11 | -0.00505 |
| 11 | `window_median_range_median` | range | 0.03106 | 0.00409 | 5/11 | 11/11 | 0.00000 |
| 12 | `window_p90_minus_p10_y_p10` | xyz | 0.02955 | 0.00391 | 3/11 | 11/11 | 0.00303 |
| 13 | `window_median_range_extent` | range | 0.02896 | 0.00351 | 2/11 | 11/11 | -0.00505 |
| 14 | `window_median_y_p10` | xyz | 0.02841 | 0.00513 | 5/11 | 11/11 | 0.00000 |
| 15 | `window_p90_minus_p10_range_extent` | range | 0.02632 | 0.00299 | 1/11 | 11/11 | 0.00000 |

## Redundancy and feature groups

Many features are related by construction: p10, p90, and extent summarize the same coordinate axis; each frame summary has window-median, window-spread, and temporal-change variants. High correlation is therefore expected and importance can be shared among substitutes. Importance does not establish causal relevance. Point-count, coordinate-axis XYZ, and range-norm contributions are evaluated with fold-consistent ablations in `model_evaluation_report.md`. Range norm is itself computed from X/Y/Z, so the coordinate-axis ablation still retains range-derived spatial information. A low or negative held-out permutation score is not evidence that a feature is useless: test-fold sizes are small and correlated features can substitute for one another.

Highest absolute-correlation pairs:
- `window_median_y_p90` / `window_median_range_p90`: r=0.9849.
- `window_median_y_robust_extent` / `window_median_range_extent`: r=0.9710.
- `median_abs_frame_change_y_p90` / `median_abs_frame_change_range_p90`: r=0.9695.
- `window_p90_minus_p10_y_median` / `window_p90_minus_p10_range_median`: r=0.9668.
- `window_p90_minus_p10_y_p90` / `window_p90_minus_p10_range_p90`: r=0.9590.

No feature met the near-zero variance threshold of 1e-12.

Per-recording means, standard deviations, and ranges for all features are in `recording_feature_summary.csv`. These summaries expose within-class recording variation for inspection and are not model inputs.
