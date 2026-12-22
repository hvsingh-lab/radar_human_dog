# V6 dataset quality report

Manifest used: `recording_manifest_template.csv`. New recordings listed: **0**; accepted: **0**; rejected: **0**; rejected frames: **0**; suspicious near-duplicate pairs: **0**. Exact byte duplicates are rejected and identified in `validated_recordings.csv`; near-duplicate flags require review and are not silently removed.

## Session/class coverage

The manifest is currently header-only. No new physical V6 recordings are available, and the existing V1–V5 recordings were not imported or relabeled as V6 sessions. No new-session evaluation can run.

## Checks and outputs

Each listed JSON is checked for root/device/demo/config/data structure, frame count, seven-value point rows, finite XYZ, timestamps, frame numbers, empty clouds, timestamp gaps, and frame discontinuities. Frame timestamps are retained in their source units; adjacent intervals above 100 are counted using the V2 threshold, and nonpositive intervals are counted separately. Only XYZ numeric validity is required for feature use; other tuple fields are not interpreted. `rejected_frames.csv`, `rejected_recordings.csv`, and `duplicate_pairs.csv` provide row-level details.

Near-duplicate screening is a conservative heuristic: equal frame count, at least 98% matching per-frame point counts, and mean normalized difference no more than 0.02 across per-frame XYZ centroid/spread signatures. It can miss duplicates with changed timing/frame alignment and can flag genuinely similar repeated behavior. It is only a review signal, not proof or an automatic exclusion.

No metrics should be computed until new multi-session recordings are present and each session contains both classes.
