# Model evaluation report

The experimental pipeline is separate from Baseline V1. It compares Extra Trees and RBF SVM using the 60 features in `features.csv`. It does not save or overwrite a trained model. Evaluation uses leave-one-recording-out cross-validation: every window from one recording is held out together, and train/test recording IDs are disjoint in every fold. The pooled out-of-fold set contains 97 windows (40 Human, 57 Dog) from all 11 recordings.

| Model | Accuracy | Human precision / recall / F1 (n=40) | Dog precision / recall / F1 (n=57) | Confusion matrix (actual rows; Human, Dog) |
|---|---:|---|---|---|
| Extra Trees | 0.9897 | 0.9756 / 1.0000 / 0.9877 | 1.0000 / 0.9825 / 0.9912 | `[[40, 0], [1, 56]]` |
| SVM | 1.0000 | 1.0000 / 1.0000 / 1.0000 | 1.0000 / 1.0000 / 1.0000 | `[[40, 0], [0, 57]]` |

These are descriptive cross-validation results, not evidence of generalization to new sessions. All Human and Dog recordings originate from different sessions, so class is confounded with session. Holding out a recording prevents windows from that same recording crossing the split, but cannot remove session-level confounding. With no session containing both classes and only 11 recordings, the available data do not support a reliable independent test of Human-versus-Dog generalization. The high scores may reflect session or environment differences. `model_evaluation.json` contains the full numerical metrics.
