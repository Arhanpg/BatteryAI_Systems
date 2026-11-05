# Phase 3 research summary

Model family selection is based **only** on mean validation SOH RMSE across seeds. Test metrics appear after selection.

- CALCE / few_shot: LSTM selected by validation RMSE 0.0559; post-selection test MAE 0.3533 ± 0.0164 across seeds.
- CALCE / zero_shot: LSTM selected by validation RMSE 0.0133; post-selection test MAE 0.3736 ± 0.0275 across seeds.
- MIT / few_shot: GRU selected by validation RMSE 0.3797; post-selection test MAE 0.0245 ± 0.0010 across seeds.
- MIT / zero_shot: LSTM selected by validation RMSE 0.0799; post-selection test MAE 0.0592 ± 0.0194 across seeds.
- XJTU / few_shot: LSTM selected by validation RMSE 0.0749; post-selection test MAE 0.0787 ± 0.0027 across seeds.
- XJTU / zero_shot: GRU selected by validation RMSE 0.0653; post-selection test MAE 0.1088 ± 0.0080 across seeds.

RUL metrics use only sequences whose end-of-life was observed. They must not be generalized to censored cells.