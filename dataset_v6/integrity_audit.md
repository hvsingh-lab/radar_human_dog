# V6 integrity audit

## Protected prior versions
Before/after SHA256 manifests cover 111 protected existing files across Baseline V1, original recordings, and V2–V5. Changed, missing, or added protected files: **0**. No protected hash changed. See `integrity_hashes_before.json` and `integrity_hashes_after.json`.

## Validation and evaluation checks
V6 evaluation status: **blocked**. Only 0 accepted session(s) are available; at least 3 independent sessions are required (5 or more recommended).

- The V6 manifest contains no imported or relabeled historical recordings. The current template is header-only, so V6 has no new recordings/windows.
- Read-only feature compatibility check compared V6 formulas with V2 original and V4 temporal outputs on the 97 existing windows: both maximum absolute differences are zero. These fixtures were not imported as V6 data.
- Evaluation is gated on at least three independent sessions (five recommended), both labels represented in every session, usable validated recordings, and no unresolved suspicious near-duplicate flags.
- When ready, the evaluator uses leave-one-session-out folds and checks both labels on the test and training sides. It uses the full predefined feature set and fixed parameters; no feature selection or parameter tuning is performed. Scaling is inside the SVM/Logistic Regression training pipelines.
- V2/V4 feature schemas are verified as 60/45/105 columns; metadata columns are not model inputs.

## Result status

The pipeline implementation and integrity checks pass. A new-session model evaluation is **not available** until genuine multi-session recordings are collected and validated. Historical V5 recording-held-out results are not combined with V6 and are not new-session evidence.
