# Dataset V2 evaluation integrity audit

## Scope and files inspected

This audit inspected `scripts/extract_features.py`, `scripts/evaluate_models.py`, `features.csv`, and `model_evaluation.json`. It independently rebuilt the windows from the copied raw JSON files and independently reran both estimators. No existing project, V2, or model file was modified. The requested report is the only new project file. The independent reproduction output is saved outside the project at `/tmp/dataset_v2_independent_reproduction.json`.

## Window and feature verification

The feature CSV contains **97 data rows**, **60 numeric feature columns**, and five non-feature bookkeeping columns (`recording_id`, `label`, filename, first frame index, last frame index). The labels are 40 Human and 57 Dog windows. Windows are non-overlapping, 10 consecutive frames, starting at indexes 0, 10, ..., 90 in each recording. Windows are omitted if a cloud is empty/non-numeric/non-finite, the point tuples are not seven values wide, frame numbers do not increment by one, or adjacent timestamps do not have a positive interval at most 100 ms.

I independently regenerated windows and the feature values directly from all 11 copied JSON files. The regenerated row order and identifiers match the CSV; all **97 × 60** numeric values match exactly (maximum absolute difference 0). The 60 columns are three summaries (window median, window p90-p10 spread, median absolute adjacent-frame change) over 20 per-frame summaries: point count; for each of X/Y/Z, median, p10, p90, p90-p10 extent, and MAD; plus the corresponding four range-norm summaries.

## Exact evaluation split

The evaluator does not create one fixed train/test partition. It performs 11 leave-one-recording-out folds. In each fold, the listed recording supplies the test windows and **all other 10 recordings** supply training windows. Thus, for example, the Human replay 64 fold trains on Human replays 65–67 and all seven Dog recordings. Every fold has both classes in training; each Dog-held-out fold trains on 40 Human windows and 47–51 Dog windows, and each Human-held-out fold trains on 30 Human and 57 Dog windows.

| Held-out recording | Test windows | Held-out class | Training windows (Human / Dog) |
|---|---:|---|---:|
| dog_replay_1 | 9 | Dog | 40 / 48 |
| dog_replay_2 | 8 | Dog | 40 / 49 |
| dog_replay_3 | 10 | Dog | 40 / 47 |
| dog_replay_4 | 10 | Dog | 40 / 47 |
| dog_replay_5 | 7 | Dog | 40 / 50 |
| dog_replay_6 | 6 | Dog | 40 / 51 |
| dog_replay_7 | 7 | Dog | 40 / 50 |
| human_replay_64 | 10 | Human | 30 / 57 |
| human_replay_65 | 10 | Human | 30 / 57 |
| human_replay_66 | 10 | Human | 30 / 57 |
| human_replay_67 | 10 | Human | 30 / 57 |

The fold code selects every row by `recording_id`; explicit inspection found **zero recording overlap** in all 11 train/test splits. No windows from the same recording appear on both sides. The entire feature CSV is scored once as pooled out-of-fold predictions (97 total). This is recording-held-out evaluation, not session-held-out evaluation.

## Leakage and prediction-time review

**Direct identifier leakage:** The evaluator excludes recording ID, label, filename, and frame-index columns from `X`. No timestamp, frame number, window start, or recording-order column is in `X`. Class labels are used as targets and metric truth only. Directory enumeration order determines row/fold iteration order, but does not supply a model feature.

**Preprocessing leakage:** SVM uses `StandardScaler` inside a scikit-learn pipeline, fitted independently on each fold’s training rows. The held-out recording is transformed with that fold’s training mean/scale. Extra Trees has no fitted scaler. There is no global scaling or feature selection before the split, and no hyperparameter search on held-out predictions in this script. This is sound for the stated fixed models.

**Prediction-time availability:** Each window’s features use only points from that window’s 10 frames. Its temporal-change terms use differences between adjacent frames within the window. Nothing uses later windows or future frames, so features can be computed once the tenth frame arrives. Frame numbers and timestamps are used as quality gates, not numerical features. This assumes the deployment feed supplies those values; if not, the gating policy needs an equivalent available signal. The reported metrics are conditional on windows passing those gates: omitted windows do not get predictions, and the report does not measure coverage or errors on skipped windows. A run of recordings in a directory has no direct input to prediction.

## Independent model reproduction and metrics

I reran the exact estimator settings and leave-one-recording-out loop independently from `features.csv`: Extra Trees with 300 estimators, balanced class weights, random state 42; and an RBF SVM with C=1, balanced class weights, with fold-local standardization. Results match `model_evaluation.json` exactly.

| Model | Accuracy | Human precision | Human recall | Human F1 | Dog precision | Dog recall | Dog F1 | Confusion matrix (actual rows: Human, Dog) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Extra Trees | 96/97 = **0.9896907** | 0.9756098 | 1.0000000 | 0.9876543 | 1.0000000 | 0.9824561 | 0.9911504 | `[[40, 0], [1, 56]]` |
| SVM | 97/97 = **1.0000000** | 1.0000000 | 1.0000000 | 1.0000000 | 1.0000000 | 1.0000000 | 1.0000000 | `[[40, 0], [0, 57]]` |

Supports are Human=40, Dog=57. These values verify the per-class precision, recall, F1, and confusion matrices in the existing report. No macro, weighted, or per-recording average metric is reported in the original JSON; none is inferred here. Metrics are window-weighted, so recordings with more accepted windows contribute more.

## Why the SVM can score 100% here

The result is plausible under this particular split, but it is not evidence of 100% real-world classification accuracy. Each held-out file is tested while other files from its same class-specific session remain in training. The classifier therefore sees other Human recordings from the Human session when a Human file is held out, and other Dog recordings from the Dog session when a Dog file is held out. It is not asked to classify a new session.

There are 97 rows but only 11 recording groups, and apparently only two session/class groups. Windows within a recording are related observations, not 97 independent recordings. Sixty correlated numeric summaries are available to a flexible RBF SVM. Stable session/environment/acquisition traits can separate the two existing groups; complete separation of these groups can yield perfect recording-held-out predictions even if the model has learned session characteristics rather than human-versus-dog traits. The point-count feature illustrates the acquisition contrast: per-recording median window point count is 68–103 for the four Human files, versus 8.5–38.5 for the seven Dog files. Point count alone is not perfectly separating across all windows, but it is a strong cue in these recordings. Spatial distribution and other features may add further session-specific cues. This is an explanation consistent with the data, not proof of which features caused the SVM result.

## Session confounding and conclusion

All Human files are from one session and all Dog files from a different session. Session and label are perfectly confounded at the session level. No split over these files can tell whether the learned distinction transfers to another session containing both classes. A new recording from either existing session is not a genuinely independent session test. Consequently, the 100% SVM and near-100% Extra Trees results describe discrimination among recordings from these two observed sessions under the selected QC rules; they do **not** establish generalization to new sessions, locations, radar setup, or subjects/animals.

For a meaningful generalization claim, future data would need multiple independent sessions with both classes represented in each session, followed by session-grouped validation or a final session-held-out test. No such result is created or claimed in this audit.
