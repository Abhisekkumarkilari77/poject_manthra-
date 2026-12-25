# Recovery study: scientific audit

**Exploratory.** Development flows only. The original status of every gap is unchanged, because no untouched data is left to confirm a result.

| Check | Result |
|---|---|
| Locked files unchanged | 267 of 267 |
| Holdout labels read | none; they are masked with -1 and training refuses them |
| Groups shared by adapt, inner, outer and holdout | none (tested) |
| Rules committed before the runs | yes, commit 810b5e9 |
| Choice committed before the outer look | yes, commit ed711e0 |
| Independent confirmation | **blocked**: no untouched comparable flows are left in the two datasets |

## Limits of this evidence

- **Outer groups are not new data.** Earlier studies used them. They only stop this study from choosing its winner on the flows that judge it.
- **Seeds are not networks.** Six seeds draw from the same two datasets.
- **Near copies.** Without them G1 passes 6 of 12 runs instead of 12.
- **Class knowledge.** G8 needs 50 attacks and 50 normal flows. Finding 50 attacks on UNSW means checking about 1,250 flows.
- **Row-level intervals.** The bootstrap for G2 and G8 resamples flows, not groups, as in the original marks. It may be too narrow.

## Effects over six seeds

95% t intervals. They show variation between runs only. No significance is claimed.

| comparison | seeds | mean | low | high | minimum | maximum |
| --- | --- | --- | --- | --- | --- | --- |
| G1 CIC → UNSW: macro-F1, pooled minus labelled flows alone | 6 | 0.007 | 0.004 | 0.010 | 0.003 | 0.013 |
| G1 UNSW → CIC: macro-F1, pooled minus labelled flows alone | 6 | -0.005 | -0.008 | -0.001 | -0.009 | -0.001 |
| G2 CIC → CIC, lightgbm: AURC, fused minus fair single signal | 6 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 |
| G2 CIC → CIC, net_full: AURC, fused minus fair single signal | 6 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 |
| G2 CIC → UNSW, lightgbm: AURC, fused minus fair single signal | 6 | 0.002 | -0.002 | 0.006 | -0.001 | 0.008 |
| G2 CIC → UNSW, net_full: AURC, fused minus fair single signal | 6 | -0.009 | -0.015 | -0.003 | -0.016 | -0.002 |
| G2 UNSW → CIC, lightgbm: AURC, fused minus fair single signal | 6 | -0.098 | -0.121 | -0.075 | -0.119 | -0.061 |
| G2 UNSW → CIC, net_full: AURC, fused minus fair single signal | 6 | -0.041 | -0.064 | -0.019 | -0.077 | -0.020 |
| G2 UNSW → UNSW, lightgbm: AURC, fused minus fair single signal | 6 | 0.000 | -0.000 | 0.000 | -0.000 | 0.000 |
| G2 UNSW → UNSW, net_full: AURC, fused minus fair single signal | 6 | -0.000 | -0.001 | -0.000 | -0.001 | -0.000 |
| G8 CIC → UNSW: macro-F1, chosen minus all 13 | 6 | 0.034 | 0.001 | 0.066 | 0.005 | 0.071 |
| G8 UNSW → CIC: macro-F1, chosen minus all 13 | 6 | 0.154 | 0.052 | 0.256 | 0.007 | 0.307 |
| G10 CIC, lightgbm: macro-F1, new policy minus always | 6 | -0.001 | -0.005 | 0.002 | -0.007 | 0.003 |
| G10 CIC, net_full: macro-F1, new policy minus always | 6 | -0.002 | -0.005 | 0.001 | -0.004 | 0.003 |
| G10 UNSW, lightgbm: macro-F1, new policy minus always | 6 | 0.001 | -0.001 | 0.003 | -0.001 | 0.004 |
| G10 UNSW, net_full: macro-F1, new policy minus always | 6 | -0.001 | -0.004 | 0.001 | -0.005 | 0.002 |
