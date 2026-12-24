# Gap 1 follow-up: few-shot target adaptation

**This uses target labels. It does not change the zero-shot Gap 1 result, which stays FAILED (0/36).**

Settings: [configs/fewshot_gap1.yaml](../../configs/fewshot_gap1.yaml). Code: [run_fewshot_gap1.py](../../scripts/run_fewshot_gap1.py). Data: [results.csv](results.csv), [summary.csv](summary.csv), [gate.json](gate.json).

## Method

- Each target is split by feature signature into a half that can be labelled and a half used only for testing.
- The model and threshold use only the labelled flows (plus source training data where stated) and are saved before the test half is scored.
- **random** labels keep the natural class mix. **balanced** labels are half attack and half benign, which assumes those examples can be found.
- A check passes with balanced accuracy >= 65%, attack recall >= 65% and false-positive rate <= 20%.
- 36 checks per row: 6 directions x 3 seeds x 2 threshold caps (5% and 10%).

## Checks passed

| Labels | Sampling | Target labels only | Source + target labels | Source model, threshold reset |
|---:|---|---:|---:|---:|
| 100 | random | 4 | 2 | 0 |
| 100 | balanced | 8 | 9 | 0 |
| 500 | random | 16 | 10 | 0 |
| 500 | balanced | 18 | 15 | 0 |
| 2,000 | random | **26** | 20 | 0 |
| 2,000 | balanced | 20 | 19 | 0 |

**No setting passes all 36.**

## What this shows

1. **Source data did not help.** Except at 100 balanced labels, a model trained on the target labels alone did at least as well as one that also used the source dataset. So this is evidence that a small local labelled set works better than transfer, not that transfer works.
2. **Resetting the threshold is not enough.** The source model with a new threshold passed 0 checks, so the problem is what the model learned.
3. **Results depend on the target.** With 2,000 random labels and target labels only, CIC passes 12/12, ToN-IoT 8/12 and UNSW 6/12.
4. **100 random labels are too few for ToN-IoT.** They contain fewer than 5 benign flows, so those 36 rows (all arms, both caps) count as not passed.

## Limits

- "Target labels only" ignores the source, so its two directions per target are the same model. Its 36 checks are 18 different results counted twice.
- An exploratory run was seen before the settings were fixed, and these datasets were studied many times. This is a retrospective study.
- Test flows come from the same dataset as the labelled flows. It says nothing about a new network or a later time.
- Passes near the limits are point estimates, with no confidence interval.
