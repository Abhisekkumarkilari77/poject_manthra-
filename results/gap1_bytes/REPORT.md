# Gap 1 retry with matched byte units

24 December 2026. Rules, fixed before training: [configs/gap1_bytes.yaml](../../configs/gap1_bytes.yaml). Code: [run_gap1_bytes.py](../../scripts/run_gap1_bytes.py).

**Result: 0/36 checks passed. Gap 1 stays failed.** Byte features helped inside each source dataset and hurt target ranking in all six directions.

## What was tested

- Zero-shot: no target label or target statistic was used in training, model choice or thresholds.
- Same rows, splits, four classifiers and choice rule as the earlier CSV run, which also passed 0/36. Only four byte features were added, so the difference comes from the bytes.
- Target labels stayed sealed until 36 output files and the config were hashed ([lock.json](lock.json)). They were then opened for one scoring run.
- One check = one direction, seed and source false-positive cap (5% or 10%). To pass: balanced accuracy ≥65%, recall ≥65%, false-positive rate (FPR) ≤20%.

## Target results

Means over three seeds and two caps. "Before" is the same pipeline without bytes. All 36 rows: [results.csv](results.csv).

| Direction | AUC before | AUC with bytes | Balanced accuracy before | With bytes | Recall | FPR | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 CIC → UNSW | 0.398 | 0.349 | 48.8% | 49.4% | 0.5% | 1.6% | 0/6 |
| E2 CIC → ToN | 0.761 | 0.702 | 59.6% | 58.4% | 37.0% | 20.2% | 0/6 |
| E3 UNSW → CIC | 0.445 | 0.396 | 44.4% | 45.3% | 8.7% | 18.2% | 0/6 |
| E4 UNSW → ToN | 0.378 | 0.328 | 42.1% | 40.9% | 4.8% | 23.0% | 0/6 |
| E5 ToN → CIC | 0.761 | 0.683 | 60.1% | 64.9% | 99.2% | 69.4% | 0/6 |
| E6 ToN → UNSW | 0.273 | 0.246 | 34.1% | 29.0% | 29.2% | 71.1% | 0/6 |

No threshold could have passed any of the 36 checks, even one chosen with the target labels.

## Why bytes did not help

On held-out **source** data, bytes raised the mean validation AUC of every classifier on every source, for example GroupDRO on CIC from 0.976 to 0.996. The models learned more about their own dataset, not about attacks in general.

The table below was made after scoring, using labels, and only as an explanation ([feature_direction.csv](feature_direction.csv)). It shows how well one feature alone ranks attacks above normal traffic. Above 0.5 means larger values point to attacks; below 0.5 means the opposite.

| Feature | CIC | ToN | UNSW (train file) | UNSW (test file) |
|---|---:|---:|---:|---:|
| TCP: mean reply packet size | 0.59 | 0.66 | 0.32 | 0.48 |
| TCP: forward share of bytes | 0.38 | 0.50 | 0.65 | 0.52 |
| UDP: total bytes | no attacks | 0.44 | 0.14 | 0.24 |
| **Share of UDP flows that are attacks** | **0%** | **80%** | **78%** | **73%** |

1. **The meaning flips.** Large replies point to attacks in CIC and ToN, and to normal traffic in UNSW.
2. **CIC has no UDP attacks in this sample** (0 of 70,719 UDP flows). A model trained on it learns that UDP is safe, but about 47% of the attacks in the UNSW target are UDP.

These are differences in which attacks each dataset contains. Better units or more flow features cannot remove them.

## Limits

- The targets were scored in earlier attempts, so this is a retrospective test, not a blind one.
- An earlier one-seed V11 screening with mixed byte units reached AUC 0.80 on E1 and 0.83 on E6. That gain did not appear here. The two pipelines differ in more than units, so the exact cause is not known.
- The three ToN training jobs first crashed because ICMP flows there have no usable byte values. [protocol_experts.py](../../src/models/protocol_experts.py) now handles a fully missing column. This was fixed before any label was opened, and it does not change the other six jobs.

## What this means

Do not tune this design further on these targets: that would be leakage. With the data available, the honest Gap 1 result is a well-supported negative one, plus the separate [few-shot study](../fewshot_gap1/REPORT.md) (26/36 with 2,000 target labels).
