# EXPLORATORY step 2: four ways to improve G1

Run on 27 December 2026. Rules: `configs/g1g8_v2/step2.json`, written before training. Numbers: `step2_runs.csv`.

**Development results only. G1 stays open.** The flows were already used, the ways were chosen after seeing earlier
results, and no never-used network is left.

Mark: recall at least 0.80 and false alarms at most 0.05 in every one of 12 runs.

| Setup | Runs met | UNSW to CIC: recall / false alarms | CIC to UNSW: recall / false alarms |
|---|---|---|---|
| Baseline (best earlier setup) | 8 | 0.988 / 0.043 | 0.937 / 0.051 |
| 1. Threshold aimed at 4% false alarms | 10 | 0.985 / 0.036 | 0.891 / 0.045 |
| 2. Cautious threshold | **11** | 0.983 / 0.032 | 0.865 / 0.041 |
| 3. LightGBM plus random forest | 4 | 0.994 / 0.045 | 0.955 / 0.051 |
| 4. Labels picked in two rounds | 6 | 0.987 / 0.040 | 0.959 / 0.053 |
| Combined (by rule: way 2 only) | 11 | 0.983 / 0.032 | 0.865 / 0.041 |

**The mark was not met.** The one miss of way 2 is from CIC to UNSW, with recall 0.727.

## Harder check: labels from the earlier half, test on the later half

| Setup | Runs met | UNSW to CIC: recall / false alarms | CIC to UNSW: recall / false alarms |
|---|---|---|---|
| Baseline | 3 | 0.683 / 0.057 | 0.908 / 0.047 |
| Way 2 | 4 | 0.566 / 0.041 | 0.731 / 0.028 |

- The high numbers above depend on labels and test flows coming from the same period.
- From UNSW to CIC, the lowest recall was 0.06 (baseline) and 0.00 (way 2). The CIC Friday attacks come at different
  times of day, so early labels need not contain the later attack types. This cause was not tested separately.
- In some runs the random labels held very few attacks (as few as 1), so those thresholds are unreliable.

## Limits
Same as `EXPLORE_REPORT.md`: one capture day per network, a failed CIC labelling check, one model family apart from way 3.
Lock files and the files they name are unchanged.
