# V5 reliability and explainability report

## Data and method

The experiment used **11 recordings** (4 Human, 7 Dog) and **97 aligned windows** (40 Human, 57 Dog). Three representations were compared: original V2 60 features, V4 temporal 45 features, and V4 combined 105 features. Every representation/model used the same 11 leave-one-recording-out test folds. All windows from the held-out recording were test rows; the other 10 recordings were training rows. No feature selection or parameter tuning was done. Feature importance was calculated only from outer-fold training data. Full fold memberships and overlap checks are in `fold_results.csv`.

## Model comparison

Accuracy is pooled across one out-of-fold prediction per window. Fold accuracy mean and SD treat each held-out recording equally; each fold contains one class only, so this SD reflects recording-level variation and the different class-specific recall outcomes. `model_comparison.csv` also gives mean/SD across folds for precision, recall, and F1 of the held-out recording’s actual class; undefined target precision (no windows predicted as that class) is represented as zero. Pooled per-class precision/recall/F1 remain in the report table below.

| Representation | Model | Accuracy | Fold accuracy mean ± SD | Human P/R/F1 | Dog P/R/F1 | Confusion matrix (actual Human, Dog rows) |
|---|---|---:|---:|---|---|---|
| Original 60 | Extra Trees | 0.9897 | 0.9848 ± 0.0503 | 0.9756 / 1.0000 / 0.9877 | 1.0000 / 0.9825 / 0.9912 | `[[40,0],[1,56]]` |
| Original 60 | SVM | 1.0000 | 1.0000 ± 0.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |
| Original 60 | Random Forest | 0.9794 | 0.9758 ± 0.0560 | 0.9750 / 0.9750 / 0.9750 | 0.9825 / 0.9825 / 0.9825 | `[[39,1],[1,56]]` |
| Original 60 | Logistic Regression | 1.0000 | 1.0000 ± 0.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |
| Temporal 45 | Extra Trees | 0.9691 | 0.9727 ± 0.0647 | 1.0000 / 0.9250 / 0.9610 | 0.9500 / 1.0000 / 0.9744 | `[[37,3],[0,57]]` |
| Temporal 45 | SVM | 0.9794 | 0.9818 ± 0.0603 | 1.0000 / 0.9500 / 0.9744 | 0.9661 / 1.0000 / 0.9828 | `[[38,2],[0,57]]` |
| Temporal 45 | Random Forest | 0.9897 | 0.9909 ± 0.0302 | 0.9756 / 1.0000 / 0.9877 | 1.0000 / 0.9825 / 0.9912 | `[[40,0],[1,56]]` |
| Temporal 45 | Logistic Regression | 0.9588 | 0.9614 ± 0.0701 | 0.9500 / 0.9500 / 0.9500 | 0.9649 / 0.9649 / 0.9649 | `[[38,2],[2,55]]` |
| Combined 105 | Extra Trees | 0.9897 | 0.9909 ± 0.0302 | 1.0000 / 0.9750 / 0.9873 | 0.9828 / 1.0000 / 0.9913 | `[[39,1],[0,57]]` |
| Combined 105 | SVM | 0.9897 | 0.9909 ± 0.0302 | 1.0000 / 0.9750 / 0.9873 | 0.9828 / 1.0000 / 0.9913 | `[[39,1],[0,57]]` |
| Combined 105 | Random Forest | 1.0000 | 1.0000 ± 0.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |
| Combined 105 | Logistic Regression | 1.0000 | 1.0000 ± 0.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40,0],[0,57]]` |

These results are reproduced from saved OOF predictions by `verify_v5.py`. They are descriptive of the fixed model settings and two existing sessions, not a search for the best model.

## Feature importance and stability

The five highest mean outer-training Extra Trees impurity importances for the original 60 features are `window_median_range_p90`, `window_median_y_p90`, `window_median_y_median`, `window_median_point_count`, and `window_median_y_robust_extent`; each entered the fold-training top 10 in all 11 folds. For temporal-only features, `centroid_y_temporal_p90_minus_p10`, `point_count_mean`, `centroid_y_temporal_sd`, and `point_count_min` entered the top 10 in all 11 folds. In the combined set, `window_median_range_p90`, `window_median_y_p90`, `centroid_y_temporal_sd`, `point_count_mean`, `centroid_y_temporal_p90_minus_p10`, and `centroid_step_y_sd` did so in all 11 folds.

The top five mean impurity importances sum to roughly 0.33 (original), 0.33 (temporal), and 0.26 (combined); the top ten sum to about 0.55, 0.56, and 0.42. This indicates concentration across several features, not one single dominant feature. Fold SD and counts are provided per feature in `feature_importance.csv`.

Permutation values are calculated on an inner-held-out recording selected from each outer training pool. They never use the outer test recording. Each inner score has only 6–10 windows and two shuffles per feature/fold, so many effects are zero or small, and some are negative. Negative values can arise from noise or correlated substitutes. Treat these values as coarse, training-pool explainability diagnostics, not precise importance estimates. They are not used for model selection.

## Correlation and redundancy

At absolute Pearson r ≥ 0.95, the full-window feature tables contain 5 highly correlated pairs in original V2, 12 in temporal-only, and 20 in combined. Examples include original Y p90 vs range p90 (r=0.9849), temporal centroid-step magnitude mean vs path length (r=1.0000; with fixed 9 steps, path length is exactly 9× the mean), and combined original/temporal point count summaries (r=0.991). Correlated features can divide or mask impurity/permutation importance, so rankings are not unique evidence of distinct signal. The complete pair table is `feature_correlation.csv`.

## Recording-level reliability

Full per-recording accuracy and target-class precision/recall/F1 are in `per_recording_analysis.csv`. The most repeated weakness is `human_replay_65`: original Extra Trees top-level models are correct on 9/10 or 10/10 depending on model, temporal-only models range from 8/10 to 10/10, and both combined Extra Trees/SVM miss 1/10. `dog_replay_6` is the weak original-feature recording for Extra Trees and Random Forest (5/6 correct). Several temporal-only errors occur in `human_replay_65`; Logistic Regression also has errors in Dog recordings 2 and 3. The small 6–10-window denominators make each error a large change in per-recording accuracy.

The `same_class_top5_mean_abs_z_shift` column compares a held-out recording’s means on its fold-training Extra Trees top five with same-class training-window means/SDs. Larger examples include Dog replay 2 (about 0.84–1.48 across representations) and Human replay 65 (about 0.83–0.92). This is a descriptive diagnostic using features ranked on training rows; it is not a calibrated outlier test. It supports recording variation within class but cannot say whether those differences are session, environment, target, or sensor effects.

## Reliability conclusion

Recording-held-out accuracy is high for most settings, yet errors cluster in a small number of recordings and the class-specific sessions are completely confounded. The apparent perfect folds should not be interpreted as reliable session transfer. There are only 11 recording groups, 97 correlated windows, and two session/class groups. A future test needs multiple sessions each containing both classes and must hold out entire sessions.
