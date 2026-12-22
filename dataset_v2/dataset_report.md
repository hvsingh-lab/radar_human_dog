# Dataset V2 audit

## Source and preservation

The dataset is built only from the 11 original JSON files in this project. Four recordings are labeled Human (`human/replay_64.json`–`replay_67.json`); seven are labeled Dog (`dog/mud dog/replay_1.json`–`replay_7.json`). Originals remain in place. Byte-for-byte copies are under `Human/` and `Dog/`; `recordings.csv` records source path, filename, recording ID, byte count, SHA-256, class, and audit details. All copied file hashes match their sources. No exact duplicate hashes were found.

## JSON structure

All 11 files parse as JSON objects with root keys `cfg`, `demo`, `device`, and `data`. `cfg` is a list of 43 TI configuration lines in each file; `demo` is `x843 Out of Box Demo`; `device` is `xWR6843`; `data` contains 100 frames per recording. Frames have `timestamp` and `frameData`. Common `frameData` keys include `error`, `demo`, `frameNum`, `pointCloud`, and `numDetectedPoints`. Tracking-related keys (`numDetectedTracks`, `trackData`, `numDetectedHeights`, `heightData`, `trackIndexes`) are not consistently present: Dog recording 1 lacks them, so they are not used as classifier features.

Each sampled point-cloud row has seven numeric values. The existing project extractor and this V2 pipeline use the first three values as XYZ coordinates. The remaining four columns are intentionally excluded because their meanings are not verified by metadata included in this project. `numDetectedPoints` is retained in frame metadata for audit only. Empty clouds occur, and point counts vary considerably. The timestamp is a numeric millisecond-scale value in these files; `frameNum` is integer-valued.

## Quality findings

All 11 files are readable and have expected device/demo fields. No exact duplicate recording was found. There are 1,100 frames: 1,089 contain a nonempty, fully numeric seven-value cloud; 11 frames are flagged for empty point clouds (all in Dog recordings 5–7). No frame is removed from the source JSON. `rejected_frames.csv` lists each flagged frame and reason. `rejected_recordings.csv` has a header and no rows because no recording failed parsing or duplicate checks.

Frame number jumps occur in Dog recording 2 (2 jumps), Dog 5 (1), and Dog 6 (1). Timestamp intervals over 100 ms occur in Dog 1 (1), Dog 2 (2), Dog 5 (1), and Dog 6 (1). These anomalies are recorded in `recordings.csv`; windows crossing them are not extracted. All other recorded frame-number steps and timestamp intervals are regular under the checks used here. There are no malformed frames beyond empty point clouds, missing timestamps, malformed point rows, or invalid numeric values.

| Recording ID | Class | Frames | Valid frames | Frame-number jumps | Timestamp gaps >100 ms |
|---|---|---:|---:|---:|---:|
| human_replay_64 | Human | 100 | 100 | 0 | 0 |
| human_replay_65 | Human | 100 | 100 | 0 | 0 |
| human_replay_66 | Human | 100 | 100 | 0 | 0 |
| human_replay_67 | Human | 100 | 100 | 0 | 0 |
| dog_replay_1 | Dog | 100 | 100 | 0 | 1 |
| dog_replay_2 | Dog | 100 | 100 | 2 | 2 |
| dog_replay_3 | Dog | 100 | 100 | 0 | 0 |
| dog_replay_4 | Dog | 100 | 100 | 0 | 0 |
| dog_replay_5 | Dog | 100 | 98 | 1 | 1 |
| dog_replay_6 | Dog | 100 | 96 | 1 | 1 |
| dog_replay_7 | Dog | 100 | 95 | 0 | 0 |

Frame timestamps and per-frame QC fields are in `metadata.csv`. Recording timestamp start/end and durations are in `recordings.csv`. Timestamps are preserved in their original numeric units; duration is end minus start (milliseconds in these recordings).

## Reproducibility

From the repository root, run:

```bash
.venv/bin/python dataset_v2/scripts/prepare_dataset.py
.venv/bin/python dataset_v2/scripts/extract_features.py
.venv/bin/python dataset_v2/scripts/evaluate_models.py
```

Preparation verifies that each V2 JSON copy matches its original. It never edits original JSON files. Feature extraction uses non-overlapping 10-frame windows, requiring nonempty finite seven-value points, consecutive frame numbers, and positive timestamp intervals no greater than 100 ms.
