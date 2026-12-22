# TI xWR6843 Human vs Dog Radar Classifier

A reproducible baseline pipeline for classifying human versus dog recordings from TI xWR6843 Out of Box Demo point clouds. The extractor uses 10-frame, non-overlapping windows and robust XYZ point-cloud summaries and temporal changes. Timestamp, frame number, file name, and recording identity are not classifier inputs. The other four point tuple columns are excluded because their meanings were not confirmed from local authoritative metadata.

## Project tree

```text
radar_human_dog/
├── README.md
├── requirements.txt
├── feature_extractor.py
├── train.py
├── predict.py
├── human_dog_model.joblib
├── dataset_audit.json
├── dataset_manifest.json
├── model_metadata.json
├── human/
│   ├── replay_64.json
│   ├── replay_65.json
│   ├── replay_66.json
│   └── replay_67.json
├── dog/
│   └── mud dog/
│       ├── replay_1.json ... replay_7.json
└── results/
    ├── dataset_audit.md
    ├── evaluation.json
    ├── confusion_matrix.png
    ├── feature_distribution.png
    ├── recording_comparison.png
    ├── leakage_audit.md
    ├── leakage_diagnostics.json
    ├── baseline_comparison.csv
    ├── permutation_results.csv
    └── prediction_analysis.csv
```

The recording JSONs are the local dataset and are not included in a source release by this project. Keep their directory layout as shown.

## Installation

From the project directory, using Python 3:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The training run in this workspace used system Python because network access prevented package installation into `.venv`. The dependencies were already installed in system Python. The commands below are the exact project commands; run them with the interpreter where requirements are installed.

## Train

```bash
python train.py
```

This audits source files, extracts valid windows, compares Random Forest, Extra Trees, SVM and HistGradientBoosting, evaluates the chronological split, selects on balanced accuracy and macro F1, and writes `human_dog_model.joblib` and evaluation outputs. Random seed is 42. Training uses each recording's first 60% of valid windows; the middle 10% is a gap; the last 30% is test. Windows are non-overlapping and rejected if they cross frame discontinuities or timestamp gaps above 100 ms.

## Predict

```bash
python predict.py "dog/mud dog/replay_1.json"
```

The output contains human and dog model scores, predicted class, and a confidence interpretation. Scores are not guaranteed certainty. A new JSON must use the supported xWR6843 OOB structure and yield at least one valid window.

## Current evaluation

The preserved baseline evaluation has 61 training and 33 test windows. Extra Trees had accuracy, balanced accuracy and macro F1 of **1.000**; its confusion matrix was `[[12, 0], [0, 21]]` for human and dog rows. Random Forest and SVM also scored 1.000; HistGradientBoosting scored 0.939 accuracy and 0.917 balanced accuracy. Full metrics are in `results/evaluation.json`; diagnostic comparisons are in `results/baseline_comparison.csv`.

This is only a chronological within-recording holdout. Human and dog recordings appear to come from separate sessions; each recording contributes one class, with no session containing both classes. Thus session and class are confounded. High scores do **not** establish generalization to unseen sessions or prove that the model learned animal-class traits rather than session-specific radar/environment characteristics. Collect multiple independent sessions containing both classes and reserve entire sessions for final evaluation.

## Audit artifacts

`dataset_manifest.json` lists recording labels, relative names, frame counts, and audit findings without duplicating raw data. `model_metadata.json` describes the preserved model and evaluation. `results/leakage_audit.md` documents diagnostics and limitations. See `dataset_audit.json` for detailed per-recording audit values.

## Dataset V2 experiment

`dataset_v2/` is a separate, reproducible dataset preparation and evaluation workspace built from byte-for-byte copies of the same 11 local JSON recordings. It does not change Baseline V1 or its model. See [dataset_v2/dataset_report.md](dataset_v2/dataset_report.md), [dataset_v2/feature_extraction_report.md](dataset_v2/feature_extraction_report.md), and [dataset_v2/model_evaluation_report.md](dataset_v2/model_evaluation_report.md) for the audit, feature definitions, and limitations.

Run the scripts in order from the project root with the existing environment:

```bash
.venv/bin/python dataset_v2/scripts/prepare_dataset.py
.venv/bin/python dataset_v2/scripts/extract_features.py
.venv/bin/python dataset_v2/scripts/evaluate_models.py
```

The new pipeline writes frame-level `metadata.csv`, recording-level `recordings.csv`, `rejected_frames.csv`, `rejected_recordings.csv`, 60-feature window rows in `features.csv`, and cross-validation metrics in `model_evaluation.json`, all under `dataset_v2/`. Model evaluation holds out complete recordings, but the class-specific sessions remain confounded, so its scores are not proof of generalization.
