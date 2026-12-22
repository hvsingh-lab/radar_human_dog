# V3 model evaluation

All rows come from the immutable V2 `features.csv`. Evaluation uses the same 11 leave-one-recording-out folds for each experiment and model. Each held-out recording is absent from training. For Top 30/20/10, Extra Trees feature ranking is fitted only to the other 10 training recordings in that fold; that fold-specific selection is shared by Extra Trees and SVM. No held-out labels or feature values enter selection. The all-60 condition uses all features.

## Subset comparison

| Feature set | Model | Features | Accuracy | Human P/R/F1 | Dog P/R/F1 | Confusion matrix (actual rows Human, Dog) |
|---|---|---:|---:|---|---|---|
| all_60 | ExtraTrees | 60 | 0.9897 | 0.976/1.000/0.988 | 1.000/0.982/0.991 | `[[40,0],[1,56]]` |
| all_60 | SVM | 60 | 1.0000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | `[[40,0],[0,57]]` |
| top_30 | ExtraTrees | 30 | 0.9691 | 0.951/0.975/0.963 | 0.982/0.965/0.973 | `[[39,1],[2,55]]` |
| top_30 | SVM | 30 | 0.9897 | 0.976/1.000/0.988 | 1.000/0.982/0.991 | `[[40,0],[1,56]]` |
| top_20 | ExtraTrees | 20 | 0.9588 | 0.950/0.950/0.950 | 0.965/0.965/0.965 | `[[38,2],[2,55]]` |
| top_20 | SVM | 20 | 0.9897 | 0.976/1.000/0.988 | 1.000/0.982/0.991 | `[[40,0],[1,56]]` |
| top_10 | ExtraTrees | 10 | 0.9691 | 0.951/0.975/0.963 | 0.982/0.965/0.973 | `[[39,1],[2,55]]` |
| top_10 | SVM | 10 | 0.9794 | 0.975/0.975/0.975 | 0.982/0.982/0.982 | `[[39,1],[1,56]]` |

Top-k features are selected independently per fold, so a “Top 10” model does not necessarily use one globally fixed set of 10 features. The exact selections are in `selected_features_by_fold.csv`.

## Feature-group ablations

These use identical folds and training-only fold feature selection is not involved: the named group is removed from the 60-feature set before fitting. They indicate reliance on feature groups within this dataset, not causal effects.

| Ablation | Model | Features kept | Accuracy | Confusion matrix |
|---|---|---:|---:|---|
| ablate_point_count | ExtraTrees | 57 | 0.9588 | `[[38,2],[2,55]]` |
| ablate_point_count | SVM | 57 | 1.0000 | `[[40,0],[0,57]]` |
| ablate_xyz | ExtraTrees | 15 | 0.9691 | `[[39,1],[2,55]]` |
| ablate_xyz | SVM | 15 | 0.9691 | `[[39,1],[2,55]]` |
| ablate_range | ExtraTrees | 48 | 0.9897 | `[[39,1],[0,57]]` |
| ablate_range | SVM | 48 | 0.9897 | `[[39,1],[0,57]]` |

## Recording-level variation and errors

Each fold contains a single class because every recording has one label; its accuracy is therefore that recording’s class-specific correct fraction, not a balanced per-recording score. Full fold outcomes are in `fold_results.csv`. Window predictions and confidence values are in `predictions.csv`. Extra Trees confidence is its maximum tree-vote probability; the SVM value is the absolute decision margin and is explicitly uncalibrated. These confidence values should not be compared numerically across model types.

Misclassified windows by experiment/model:
- ablate_point_count / ExtraTrees: 4; human_replay_65 window 10 (Human→Dog); human_replay_67 window 80 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- ablate_range / ExtraTrees: 1; human_replay_65 window 70 (Human→Dog).
- ablate_range / SVM: 1; human_replay_65 window 70 (Human→Dog).
- ablate_xyz / ExtraTrees: 3; human_replay_65 window 10 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- ablate_xyz / SVM: 3; human_replay_64 window 30 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- all_60 / ExtraTrees: 1; dog_replay_6 window 80 (Dog→Human).
- top_10 / ExtraTrees: 3; human_replay_65 window 10 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- top_10 / SVM: 2; human_replay_65 window 10 (Human→Dog); dog_replay_6 window 80 (Dog→Human).
- top_20 / ExtraTrees: 4; human_replay_65 window 10 (Human→Dog); human_replay_67 window 80 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- top_20 / SVM: 1; dog_replay_6 window 80 (Dog→Human).
- top_30 / ExtraTrees: 3; human_replay_65 window 10 (Human→Dog); dog_replay_6 window 40 (Dog→Human); dog_replay_6 window 80 (Dog→Human).
- top_30 / SVM: 1; dog_replay_6 window 80 (Dog→Human).

## Interpretation limits

The V2 sessions remain confounded with class: the Human recordings come from one session and Dog recordings from another. These are recording-held-out, not session-held-out scores. The 97 windows are correlated observations from 11 files, and there are only two class-specific session groups. Strong results, stable ranks, or low error counts do not establish generalization to unseen sessions or establish animal-class-specific features.
