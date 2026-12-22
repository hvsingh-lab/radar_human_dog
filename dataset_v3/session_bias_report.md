# V3 session-bias investigation

## What the recording metadata permits

The V2 inventory and reports identify four Human recordings from one session and seven Dog recordings from another. There is no session identifier that varies independently of label. Consequently, a statistical model of session versus class is not identifiable: session and class are perfectly confounded. Holding out a recording leaves other recordings from that same session in training.

## Recording-specific measurements

See `feature_importance.csv` for each feature’s class means, fold-training importance, and held-out permutation contribution, and `feature_correlation.csv` for pairwise correlation. The per-recording point-count summaries in `robustness_report.md` show a marked observed difference: Human recording medians are generally higher than Dog recording medians. Those data may encode class, session, sensor placement, scene, configuration/acquisition conditions, or a mixture. Existing files do not separate these explanations. Spatial features also describe where points occur in the radar coordinate frame and can capture scene/setup differences as well as body shape or movement.

## Importance stability

Importance CSV reports standard deviation across fold training fits and how often each feature fell in the training-only top 10 and top 30. Five features appeared in the top 10 in all 11 training folds: `window_median_range_p90`, `window_median_y_p90`, `window_median_point_count`, `window_median_y_median`, and `window_p90_minus_p10_z_p90`. This consistency is within the same two session groups; it does not establish that they distinguish species independently of session. Permutation importance is aggregated from held-out recordings, but each fold has only 6–10 samples and correlated feature substitutes make importance unstable. Different top-k selections and differences between impurity and permutation rank should be read as uncertainty, not as proof of unique discriminative traits.

## Conclusion

The experiments test whether features distinguish recordings under recording-level holdout within the two observed sessions. They cannot determine whether models identify Human/Dog traits rather than session-specific radar/environment patterns. The 100% V2 SVM result and any V3 result must not be described as demonstrated cross-session generalization. A future evaluation needs multiple sessions that each include both classes and a session-held-out design.
