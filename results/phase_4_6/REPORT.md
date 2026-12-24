# Gap 4 and Gap 6 on the 18 frozen CSV models

Run on 24 December 2026. Rules: [configs/phase_4_6.yaml](../../configs/phase_4_6.yaml), fixed before these runs. Code: [run_phase_4_6.py](../../scripts/run_phase_4_6.py). Frozen settings: [lock.json](lock.json).

| Gap | Result | Status |
|---|---|---|
| 4 · Robustness | 43 of 54 checks within 5 points | **Partially filled** |
| 6 · Explanation cost | 18 of 18 runs save at least 10% with identical explanations | **Filled, for these 18 models** |

This is not a blind study. Earlier results on the same datasets had been seen.

## A bug found on the way

`results/v3/gap1/run_v3_gap1.py` passed `correct` and `hard` in swapped order to the trigger calibration. For E2, E4, E5 and E6 (12 of the 18 models) this left the risk score as "validity only" with threshold 0, so almost no flow was explained.

- **Not affected:** model predictions, so Gap 1 and Gap 4. The Gap 2 and 3 results regenerated on 24 December use the signals directly.
- **May be affected:** older results that used the combined risk score or trigger of these 12 models. They have not been traced one by one.
- The same swapped order is in `results/v3/gap3_ext/run_v3_gap3_ext.py`. The V4 reassessment already reran that study in the correct order.
- **Repair used here:** the trigger was recalibrated on source data only and stored in `lock.json`. The frozen model files were not rewritten.

## Gap 4: matched measurement noise

Each run used at least 1,005 matched flows, clean and noisy. A loss passes when its upper 95% bound is 5 points or less.

| Noise | Runs passing |
|---|---:|
| Duration ±5% (the registered condition) | 18/18 |
| Packet counts ±5%, plus one packet lost or repeated in 10% of directions | 9/18 |
| Both together | 16/18 |

- Worst upper bounds: balanced accuracy 8.9 points, attack recall 9.6, false-positive rate 13.0.
- Packet noise fails in E1 (seeds 11, 22), E2 (all seeds), E5 (all seeds) and E6 (seed 11).
- **Stability here is weak evidence.** Clean attack recall reaches 50% in only 1 of 18 runs. A model that detects few attacks has little to lose.
- The registered rule alone would pass. The stricter three-condition rule was fixed before the run, so it is the one reported.

Data: [gap4_quality.csv](gap4_quality.csv), [gap4_gate.json](gap4_gate.json).

## Gap 6: explanation cost

Each run used 500 target flows and the median of 5 repeats. The comparison is against explaining every flow with no reuse. Screening and lookup time are included. The new method (1) explains only flagged flows and (2) explains identical flows once.

| Direction | Lowest saving of its 3 seeds |
|---|---:|
| E1 CIC → UNSW | 88.5% |
| E2 CIC → ToN | 76.8% |
| E3 UNSW → CIC | 15.8% |
| E4 UNSW → ToN | 27.1% |
| E5 ToN → CIC | 33.6% |
| E6 ToN → UNSW | 48.0% |

- Average total saving 60.8%. Lowest 15.8%.
- Every flagged flow was explained. The largest difference from direct SHAP values was 0.
- **Where the saving comes from:** reuse alone saves at least 10% in 17 of 18 runs. The risk trigger adds at least 10% on top of reuse in 16 of 18. In E3 seed 11 almost all of it is reuse.
- Three processes timed at the same time, so single times are noisy. Counting explained rows instead of time, every run still saves at least 18.2%.

### Limits

- Reuse depends on the batch size (500 here). Smaller batches repeat fewer flows.
- Only the 18 frozen CSV Random Forests were tested. Any other final model, including Track B, needs the same test.
- Saving time says nothing about whether the explanations are reliable. That is Gap 5.

Data: [gap6_cost.csv](gap6_cost.csv), [gap6_gate.json](gap6_gate.json).

The numbered gate files in `results/final_gap_resolution_v9/` describe the earlier uniform review and were left unchanged.
