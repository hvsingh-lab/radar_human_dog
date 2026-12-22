# V3 robustness analysis

Robustness checks use only real V2 windows and fold predictions; no point clouds or feature rows were synthetically perturbed.

## Variation across held-out recordings

See fold results for each subset/model and per-window details in predictions. For each selected model setting, recording-level accuracy is based on 6–10 windows from a single held-out class. This small denominator makes per-recording fractions coarse and unstable. Top-k selection may change from fold to fold; inspect `selected_features_by_fold.csv`.

| Recording | Class | Accepted windows | Median window point count | Min | Max |
|---|---|---:|---:|---:|---:|
| dog_replay_1 | Dog | 9 | 18.50 | 8.00 | 70.50 |
| dog_replay_2 | Dog | 8 | 38.50 | 10.50 | 139.00 |
| dog_replay_3 | Dog | 10 | 29.25 | 7.00 | 44.00 |
| dog_replay_4 | Dog | 10 | 8.50 | 7.00 | 28.50 |
| dog_replay_5 | Dog | 7 | 12.00 | 6.50 | 39.00 |
| dog_replay_6 | Dog | 6 | 14.75 | 4.50 | 60.50 |
| dog_replay_7 | Dog | 7 | 12.50 | 5.50 | 38.00 |
| human_replay_64 | Human | 10 | 95.50 | 63.50 | 109.00 |
| human_replay_65 | Human | 10 | 68.00 | 7.50 | 104.50 |
| human_replay_66 | Human | 10 | 88.50 | 38.50 | 123.00 |
| human_replay_67 | Human | 10 | 103.25 | 43.00 | 149.00 |

## Empty clouds and missingness

V2 frame metadata contains 1089 valid frames and 11 flagged frames. Empty clouds are reported in V2 `rejected_frames.csv`; windows touching an empty cloud are omitted, as are windows crossing frame-number/timestamp discontinuities. V3 metrics are conditional on accepted windows. There is no prediction or accuracy estimate for a window with an empty cloud, and the existing recordings do not support a controlled missingness experiment. This changes coverage and may change the evaluated window mix.

## Sensitivity to point-count and spatial measurements

The point-count and coordinate-axis XYZ/range-norm feature-group ablations in `model_evaluation_report.md` compare held-out performance when each group is unavailable. Range norm is derived from XYZ, so coordinate-axis ablation retains a spatial distance signal. `observed_window_change_summary.csv` quantifies absolute feature changes between consecutive accepted windows from the same recording; these are naturally observed changes, not controlled small perturbations. Across observed adjacent windows, point_count: median across features of median adjacent-window absolute changes = 12; range: median across features of median adjacent-window absolute changes = 0.2794; xyz: median across features of median adjacent-window absolute changes = 0.1847. `prediction_stability.csv` reports whether predictions changed between adjacent accepted windows. These files indicate how real within-recording variation aligns with predictions in this small sample, but do not prove tolerance to a particular measurement error. No point additions/removals, coordinate shifts, or jitter were applied because there is no validated sensor-noise model.

## Dependence on individual recordings

Fold-level outcomes and all error windows are listed in `fold_results.csv` and `predictions.csv`. High aggregate metrics can be dominated by recording-specific acquisition patterns. Because recordings are nested within two class-specific sessions, this experiment cannot distinguish stable class cues from session cues. No independent session is available for a robustness claim.
