# Dataset audit

11 recordings, 100 frames each. All configurations are embedded in `cfg`; compare in JSON. Windows are 10 frames, skip discontinuities and gaps >100 ms. No recording metadata is a feature.

| Recording | Class | Frames | Empty | Points min/median/max | Discontinuities | Windows |
|---|---|---:|---:|---|---|---:|
| human/replay_64.json | human | 100 | 0 | 16/93.5/149 | [] | 10 |
| human/replay_65.json | human | 100 | 0 | 6/64.0/149 | [] | 10 |
| human/replay_66.json | human | 100 | 0 | 22/86.0/149 | [] | 10 |
| human/replay_67.json | human | 100 | 0 | 5/94.5/149 | [] | 10 |
| dog/mud dog/replay_1.json | dog | 100 | 0 | 2/21.5/119 | [] | 9 |
| dog/mud dog/replay_2.json | dog | 100 | 0 | 4/37.0/149 | [41, 60] | 8 |
| dog/mud dog/replay_3.json | dog | 100 | 0 | 3/23.0/95 | [] | 10 |
| dog/mud dog/replay_4.json | dog | 100 | 0 | 2/9.0/47 | [] | 10 |
| dog/mud dog/replay_5.json | dog | 100 | 2 | 0/15.0/91 | [77] | 9 |
| dog/mud dog/replay_6.json | dog | 100 | 4 | 0/10.5/83 | [71] | 9 |
| dog/mud dog/replay_7.json | dog | 100 | 5 | 0/8.0/70 | [] | 10 |

Class balance by recording: 4 human, 7 dog. Each file appears to represent one shared class session; this test cannot establish unseen-session generalization.
