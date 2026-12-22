# V5 session-bias analysis

## Confounding

The verified inventory has four Human recordings from one session and seven Dog recordings from another. There is no session with both labels and no independent variation of class within session. Session and class are therefore perfectly confounded in these data. V5 holds out one recording at a time, but other recordings from the same class-specific session remain in training. It cannot estimate whether a feature represents class or session, and no statistical adjustment can resolve that design limitation.

## Recording and feature differences

The top original features repeatedly include Y-coordinate/range summaries and point count. Temporal-only importance repeatedly includes centroid Y variability, point-count statistics, and centroid step/path features. Combined importance includes both groups. This shows that these measurements separate the two observed sets under the current folds, not that they are uniquely class-specific.

Per-recording mean window point counts illustrate both between-group contrast and within-class spread. Human means are about 61.8–98.0; Dog means are about 11.6–53.8. Human replay 65 is lower than the other Human recording means, while Dog replay 2 is much higher than the other Dog means. The within-recording feature ranges also overlap substantially: Human replay 65 has window point-count values from 7.5 to 104.5, while Dog replay 2 reaches 139. The separation is strong in aggregate but not a simple fixed threshold and varies by recording.

Using fold-training top-five features, the descriptive same-class standardized shift is larger for Dog replay 2 and Human replay 65 than for many other files. Those recording profiles coincide with some model errors. This is evidence of recording-level heterogeneity. It does not identify a cause: distance, point-cloud density, spatial scene, tracking/detection behavior, sensor setup, and the target itself can all affect these summaries.

## Importance limitations

Extra Trees impurity importance is trained only on outer-training data. Permutation importance uses an inner-held-out recording drawn from that same outer-training pool, never the outer test recording. Inner validation is small and per-feature permutation can understate the importance of correlated feature groups. High correlation is present in all three representations, including exact redundancy between centroid-step mean magnitude and path length. Importance ranks should be read as fold-dependent summaries, not causal explanations.

## Conclusion

These recordings cannot statistically separate class effects from session effects. Recording-held-out accuracy, consistent feature ranks, or a perfect confusion matrix cannot establish generalization to unseen sessions, subjects, places, or radar configurations. The required next dataset for that claim is class-balanced across multiple independent sessions, followed by session-held-out evaluation.
