# Dataset V6: multi-session generalization pipeline

V6 provides a protocol, manifest-driven quality checks, compatible feature extraction, and a session-held-out evaluator. **No new recordings are currently present**, so no new-session model metrics are available. The existing V1–V5 recordings were not imported or relabeled as new sessions.

## Workflow

1. Follow `recording_protocol.md` and collect new raw xWR6843 JSON recordings. Every session must include Human and Dog; at least 3 independent sessions are required to run the evaluator, with 5 or more recommended.
2. Copy `recording_manifest_template.csv` to `recording_manifest.csv`, fill one row for each genuinely new recording, and put each JSON below `recordings/<session_id>/<label>/`.
3. Run from the repository root with the project virtual environment:

```bash
.venv/bin/python dataset_v6/validate_recordings.py
.venv/bin/python dataset_v6/extract_features.py
.venv/bin/python dataset_v6/train_and_evaluate.py
.venv/bin/python dataset_v6/verify_feature_compatibility.py
.venv/bin/python dataset_v6/verify_v6.py
```

The validator writes frame/recording QC, SHA256 values, exact-duplicate checks and heuristic near-duplicate flags. Near-duplicate flags require review. Extraction uses non-overlapping 10-frame windows and writes original 60, temporal 45, and combined 105 features. It does not interpret the last four point tuple values. The evaluator uses leave-one-session-out folds and refuses to report scores unless every session has both labels and enough independent sessions are present. No feature selection or tuning is used; SVM/Logistic Regression scaling is fitted inside each training fold.

## Current status

The manifest is header-only, with zero new recordings and zero windows. `dataset_quality_report.md` records this. `train_and_evaluate.py` therefore produces a blocked status and no new-session metrics. `model_evaluation_report.md` explicitly distinguishes this from historical V5 recording-held-out results.

The before/after protected-file hashes are in `integrity_hashes_before.json` and `integrity_hashes_after.json`; `integrity_audit.md` summarizes the comparison. V1–V5 remain untouched.
