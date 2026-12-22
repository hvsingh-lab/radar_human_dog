# V4 temporal feature extraction

V4 reads the 11 copied V2 JSON recordings and V2’s verified `features.csv`. It aligns to the same 97 accepted, non-overlapping windows of 10 frames. It adds **45 temporal features**, producing 105 combined features. Row IDs, labels, filenames, and frame boundaries are metadata and never model inputs. The extractor verifies row/window alignment and writes `temporal_features.csv` and `combined_features.csv` only inside V4.

## Field support and semantics

The V2 audit found `frameData.pointCloud` in every recording and seven numeric values per point. V2’s existing pipeline treats the first three columns as XYZ and excludes the other four because their meanings were not established in project metadata. V4 follows that convention: all new motion-like statistics use only successive point-cloud XYZ coordinates. `frameData.frameNum` and frame-level `timestamp` are used only to validate consecutive frames and positive intervals no greater than 100 ms, matching the V2 acceptance rule. They are not model inputs. No Doppler, tracker, or inferred velocity field is used.

“Centroid” here means the arithmetic mean of the detected XYZ points in one frame. “Spread” means per-axis p90 minus p10 within that frame. Frame-to-frame centroid displacement is the coordinate difference between adjacent frame centroids in the original coordinate values, without time normalization. It is a detected-point-cloud displacement summary, not a verified object trajectory or physical velocity. If the detected point set changes, the centroid can move even when the underlying object does not translate. Its units are inherited from the source coordinates, which this project does not independently establish.

## The 45 temporal features

- **Point count (7):** window mean, SD, min, max, p90-p10 range, mean absolute adjacent-frame change, and SD of signed adjacent-frame change.
- **Centroid variability (6):** temporal SD and p90-p10 range of frame centroids for X, Y, and Z.
- **Spatial spread (12):** for each axis, mean and temporal SD of the frame’s point-cloud p90-p10 spread, plus mean signed and mean absolute adjacent-frame spread change.
- **Centroid displacement by axis (9):** for each axis, mean signed step, step SD, and mean absolute step.
- **Movement consistency and magnitude (11):** mean/median/SD/max displacement magnitude, summed path length, first-to-last net displacement, net/path efficiency, mean/SD/min cosine between successive nonzero displacement directions, and fraction of adjacent centroid steps with magnitude at most 1e-12 coordinate units.

Direction cosines are computed only for successive nonzero steps. A path efficiency near one means the observed centroid path is relatively straight over that window; it does not imply a tracked person/dog trajectory. The near-zero threshold is a numerical coordinate comparison, not a claim that the target is physically stationary. No filtering, coordinate transformation, interpolation, or point synthesis is applied. The features use the whole 10-frame window and can be computed once its final frame arrives.

V2 already contains temporal summaries of frame-level point count and spatial summaries (`median_abs_frame_change_*`). V4 adds explicit centroid displacement/path and spread-change descriptions; these are not independent of V2 information and can be correlated with existing features.
