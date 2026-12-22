# V6 model evaluation report

**V6 evaluation not run.** Only 0 accepted session(s) are available; at least 3 independent sessions are required (5 or more recommended).


## Historical V5 reference (not V6 performance)

These values are from V5 recording-held-out folds over the existing class-confounded sessions. They are shown only as historical context and are not combined with, or presented as, new-session evaluation.

| Feature set | Model | Recording-held-out accuracy |
|---|---|---:|
| original_60 | ExtraTrees | 0.9897 |
| original_60 | SVM | 1.0000 |
| original_60 | RandomForest | 0.9794 |
| original_60 | LogisticRegression | 1.0000 |
| temporal_45 | ExtraTrees | 0.9691 |
| temporal_45 | SVM | 0.9794 |
| temporal_45 | RandomForest | 0.9897 |
| temporal_45 | LogisticRegression | 0.9588 |
| combined_105 | ExtraTrees | 0.9897 |
| combined_105 | SVM | 0.9897 |
| combined_105 | RandomForest | 1.0000 |
| combined_105 | LogisticRegression | 1.0000 |

No V6 performance numbers are produced from historical V1–V5 recordings. After the manifest contains sufficient independently collected sessions, both labels in every session, validated files, and no unresolved near-duplicate flags, run this script again. The evaluation then uses leave-one-session-out folds; no model tuning or supervised feature selection occurs.
