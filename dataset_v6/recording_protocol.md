# V6 multi-session recording protocol

## Purpose and session design

V6 is intended to test transfer to unseen sessions. A session is one independently scheduled collection occasion with a documented setup. The current V1–V5 recordings are historical and must not be copied into V6 or relabeled as new sessions.

Collect at least **five independent sessions** if practical; the evaluator requires at least three and reports that this is only a minimum. Every session must include both Human and Dog recordings. The evaluator holds out one complete session at a time, so a fold is valid only when the test session contains both labels and the remaining sessions also contain both.

Recommended minimum per session: three separate recordings per class, with each recording approximately 100 frames to match the existing recording duration. Alternate/randomize class order across sessions to avoid always recording one class first. Do not treat repeated windows from one file as independent recordings. Session independence should come from separate collection occasions, ideally different days, with the date and setup changes recorded. Keep the radar configuration fixed unless a deliberate setup variation is documented and balanced across both classes.

## Setup and measurements

Use the TI xWR6843 and the supported x843 Out of Box Demo JSON format. Record radar position (height and relation to the subject), radar orientation in degrees, approximate subject distance in metres, and subject orientation (for example facing, side-on, or moving across the field of view). Keep the intended class comparison conditions as alike as practical: similar distance ranges, position, background, frame/config settings, and recording duration. Document unavoidable differences instead of silently changing protocol.

Do not use or collect camera footage for this dataset. The JSON `pointCloud` rows contain seven values in current recordings; V2 verifies only the first three as XYZ for features and leaves the other four uninterpreted. V6 follows that rule. It does not treat a tuple column as velocity.

## IDs, files, and timestamps

Use session IDs such as `S001`, recording IDs unique across the whole V6 dataset such as `S001_H_01` and `S001_D_01`, and exact labels `Human` or `Dog`. Place raw JSON under:

```text
dataset_v6/recordings/<session_id>/<label>/<recording_id>.json
```

Copy the metadata header from `recording_manifest_template.csv` into a filled manifest (the template itself is the input path by default) and add one row per recording. Do not alter the JSON. `recording_date_utc` is the collection date/time in ISO-8601 UTC. The frame `timestamp` remains as supplied in JSON; the validator checks positive adjacent gaps and flags gaps over 100 ms. Frame timestamps are not model inputs.

Record `configuration_id` consistently (for example a hash or stable name for the same `cfg` settings), `operator_id` as a local non-identifying code, and concise environment notes. Keep raw filenames and metadata aligned. Store no unnecessary personal identifiers.

## Before evaluation

1. Add only genuinely new recording rows and JSON files.
2. Run `validate_recordings.py`; review every flagged frame, duplicate, and session/class count.
3. Review and accept the data-quality report before feature extraction. Exact duplicates are not scored; near-duplicate flags are warnings for human review and are never silently deleted.
4. Run `extract_features.py`. It uses non-overlapping 10-frame windows and the existing 100 ms/continuous-frame rule.
5. Run `train_and_evaluate.py`. It stops without metrics if fewer than three sessions are available, any session lacks either class, or the training side of a fold lacks a class.

No V6 evaluation result exists until new recordings are physically collected, validated, and added. Existing V1–V5 scores are only historical recording-held-out references.
