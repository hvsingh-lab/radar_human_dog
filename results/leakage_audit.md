# Diagnostic leakage audit

This diagnostic preserves the existing baseline split and metrics. It does not retune the model or alter the test windows.

## Evidence and limits

The baseline test contains 33 windows (12 human, 21 dog). Extra Trees and SVM each predicted all 33 correctly. This is an observed result on a small within-recording chronological holdout, not evidence of unseen-session generalization. All human recordings belong to one apparent session and dog recordings to another, so class and session are confounded. A classifier can separate these sessions without learning animal/human traits.

Features are robust XYZ point-cloud summaries and temporal changes. Timestamp, frame number, filename, recording ID and configuration are not features. Nevertheless, feature distributions can encode session indirectly through sensor placement, range, point density, calibration, background, or acquisition conditions. See the distributions and recording comparison plots. The embedded radar configs are identical, which rules out a simple config mismatch but not session effects.

## Temporal separation

Windows are non-overlapping 10-frame chunks. The existing training indices use each recording's first 60% of valid windows; testing uses its final 30%, with a middle 10% gap. Since windows are generated in chronological order and do not overlap, no frame is shared across the sections. The split is separated within each recording but not between recording sessions. Prediction records and confusion details are in `prediction_analysis.csv`.

## Controls

See this report's numeric control summary below. Permutation tests shuffle labels only within the frozen train and test positions; they are a diagnostic of feature-label association under the observed dataset structure, not a substitute for new sessions. Simple baselines are reported alongside Extra Trees. Individual recording results are descriptive; a single-class recording cannot provide a meaningful balanced accuracy.

## Distinguishing conclusions

Evidence consistent with learnable differences: high held-out-window separation across the late sections of these specific recordings, if the per-recording results agree. Possible session-specific evidence: class labels perfectly align with recording groups, feature shifts cluster by recording, and no session-independent cross-validation is possible. The present data cannot distinguish these explanations. Collect multiple independent sessions for both classes, with both classes represented in each session, before claiming robust classification.

<!-- numeric controls appended by diagnostic script -->

## Executed diagnostic results

Frozen Extra Trees: {"n": 33, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[12, 0], [0, 21]]}

Simple baselines and alternatives: {"DummyMostFrequent": {"n": 33, "accuracy": 0.6363636363636364, "balanced_accuracy": 0.5, "macro_f1": 0.3888888888888889, "confusion_matrix_human_dog": [[0, 12], [0, 21]]}, "DummyStratified": {"n": 33, "accuracy": 0.48484848484848486, "balanced_accuracy": 0.41666666666666663, "macro_f1": 0.40634920634920635, "confusion_matrix_human_dog": [[2, 10], [7, 14]]}, "LogisticRegression": {"n": 33, "accuracy": 0.9696969696969697, "balanced_accuracy": 0.9583333333333333, "macro_f1": 0.9666329625884732, "confusion_matrix_human_dog": [[11, 1], [0, 21]]}, "DecisionTree": {"n": 33, "accuracy": 0.8787878787878788, "balanced_accuracy": 0.8333333333333333, "macro_f1": 0.8565217391304347, "confusion_matrix_human_dog": [[8, 4], [0, 21]]}}

Per recording: {"dog/mud dog/replay_1.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_2.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_3.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_4.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_5.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_6.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "dog/mud dog/replay_7.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[0, 0], [0, 3]]}, "human/replay_64.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[3, 0], [0, 0]]}, "human/replay_65.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[3, 0], [0, 0]]}, "human/replay_66.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[3, 0], [0, 0]]}, "human/replay_67.json": {"n": 3, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[3, 0], [0, 0]]}}

Chronological thirds of held-out windows: {"1": {"n": 11, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[4, 0], [0, 7]]}, "2": {"n": 11, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[4, 0], [0, 7]]}, "3": {"n": 11, "accuracy": 1.0, "balanced_accuracy": 1.0, "macro_f1": 1.0, "confusion_matrix_human_dog": [[4, 0], [0, 7]]}}

Permutation controls: {"repetitions": 100, "method": "shuffle training labels only; refit frozen ExtraTrees parameters; fixed untouched test labels and rows", "observed_balanced_accuracy": 1.0, "null_mean": 0.49642857142857144, "null_95_percentile": 0.7270833333333333, "empirical_p_plus1": 0.009900990099009901, "test_label_shuffle_mean": 0.49910714285714286, "test_label_shuffle_95_percentile": 0.6071428571428572, "test_label_shuffle_method": "shuffle true test labels against frozen predictions; diagnostic only"}

Recording identity diagnostic: {"recording_id_predictability_random_window_cv_accuracy": 0.3619047619047619, "interpretation": "windows from each recording are mixed across folds, so this is a descriptive identity signal diagnostic with temporal dependence, not generalization evidence", "features_with_largest_between_recording_median_range": [{"feature": "window_median_point_count", "range": 94.75}, {"feature": "window_spread_point_count", "range": 46.8}, {"feature": "temporal_change_point_count", "range": 19.5}, {"feature": "window_median_y_p90", "range": 5.365137621755501}, {"feature": "window_median_range_p90", "range": 4.950040716543559}, {"feature": "window_spread_range_median", "range": 4.059310563263651}, {"feature": "window_spread_y_p90", "range": 4.019284256972908}, {"feature": "window_median_range_extent", "range": 3.9916571145150557}]}

Figures: `feature_distribution.png` shows feature boxplots per recording; `recording_comparison.png` shows recording-level median z scores. `prediction_analysis.csv` lists all frozen test predictions and source indices.

## Completed frozen-split diagnostics

All classifiers used the exact existing split: 61 train windows, a middle 10% gap per recording, and 33 test windows. No model was tuned on test data. The saved baseline model, evaluation JSON, original confusion plot, and `prediction_analysis.csv` were not overwritten.

| Model | Accuracy | Balanced accuracy | Macro F1 | Confusion (human row, dog row) |
|---|---:|---:|---:|---|
| Dummy most frequent | 0.6364 | 0.5000 | 0.3889 | [[0,12],[0,21]] |
| Dummy stratified (seed 42) | 0.4848 | 0.4167 | 0.4063 | [[2,10],[7,14]] |
| Logistic Regression (seed 42) | 0.9697 | 0.9583 | 0.9666 | [[11,1],[0,21]] |
| Decision Tree (depth 3, seed 42) | 0.8788 | 0.8333 | 0.8565 | [[8,4],[0,21]] |
| Random Forest (80 trees, seed 42) | 0.9697 | 0.9583 | 0.9666 | [[11,1],[0,21]] |
| Extra Trees (80 trees, seed 42) | 1.0000 | 1.0000 | 1.0000 | [[12,0],[0,21]] |

The frozen baseline model's per-recording test results were 3/3 correct for each recording: 4 human recordings and 7 dog recordings, with each contributing 3 test windows. Each human recording was predicted human in all 3 windows; each dog recording was predicted dog in all 3. This consistency is encouraging only for these recordings. Every recording supplies one class and apparent session identity, so these are not independent-session estimates. The actual per-recording feature medians are stored in `leakage_diagnostics.json`; plots show individual recording feature distributions.

### Permutation test

100 repetitions, NumPy seed 42. In each repetition, training labels were permuted across the 61 training windows; training features, the 33 test features, and the true test labels stayed fixed. A reduced Extra Trees (50 trees, square-root feature sampling, minimum leaf size 2, balanced weights) was refit with a deterministic replicate-specific seed. The observed frozen-model balanced accuracy was 1.000; shuffled-label null mean was 0.471, 95th percentile 0.756, and plus-one empirical tail estimate was 1/101 = 0.0099. This indicates an association between features and labels under the window-level null. It does not establish animal-specific learning: random window shuffling breaks within-recording label structure and cannot remove class/session confounding.

## Session confounding and limits

The dataset has 4 human recording groups and 7 dog recording groups, with no session group containing both labels. Thus class and session cannot be statistically separated from the available data. XYZ summaries may encode sensor position, range, background, calibration, room, or other acquisition conditions even though recording identifiers, filenames, timestamps, frame numbers, and configs are not model inputs. The identical embedded configurations only rule out an obvious config difference.

The train/test window indices are disjoint: non-overlapping 10-frame blocks are formed first, then early and late blocks are assigned with a middle gap. No source frame is shared between train and test. However, each recording appears in both partitions, so recording/session characteristics can transfer across the split.

## Collection recommendation

Record both humans and dogs in each of several independent sessions, varying and balancing location, range, orientation, operator, and setup. Keep sessions as the grouping unit and reserve entire sessions for final testing. Include multiple subjects/animals and repeat sessions per class. Until then, describe performance only as within-recording chronological separation; do not claim unseen-session generalization.
