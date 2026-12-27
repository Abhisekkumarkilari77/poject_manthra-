# EXPLORATORY: G1 and G8 on flows rebuilt from raw captures

Run on 27 December 2026. Rules: `configs/g1g8_v2/explore.json`, written before training. Numbers: `explore_runs.csv`.

**These are development results. They do not fill G1 or G8.** The CIC Friday labelling gate failed, one capture day
is used per network, and no never-used network is left for a final test.

## Data
| Network | Flows | Attacks | Note |
|---|---|---|---|
| UNSW-NB15 | 178,479 | 14,324 | 8 captures |
| CIC-IDS2017 Friday | 255,779 | 38,428 | conflicting and unmatched flows left out; botnet, port scan, DDoS |

Identical flows are capped at 20. LightGBM only, six seeds, both directions.

## G1: trained on one network, tested on the other (means of six seeds)

| Setup | UNSW to CIC: recall / false alarms | CIC to UNSW: recall / false alarms | Runs meeting the mark (of 12) |
|---|---|---|---|
| Old 13 features, no target labels | 0.977 / 0.723 | 0.653 / 0.398 | 0 |
| New features, no target labels | 0.774 / 0.711 | 0.767 / 0.288 | 0 |
| Old 13 features, 500 labels | 0.956 / 0.036 | 0.660 / 0.055 | 5 |
| New features, 500 labels | 0.984 / 0.040 | 0.935 / 0.053 | 6 |
| Stable new features, 500 labels | 0.982 / 0.040 | 0.928 / 0.056 | 6 |
| New features + normal-traffic score, 500 labels | 0.988 / 0.043 | 0.937 / 0.051 | 8 |

Mark: recall at least 0.80 **and** false alarms at most 0.05 in every run. **No setup met it.**

- The clearest gain is CIC to UNSW with 500 labels: recall rose from 0.66 with the old features to 0.93 to 0.94.
- Without target labels every setup raises 29% to 72% false alarms (means), so it is not usable.
- Most misses of the mark from CIC to UNSW are false alarms slightly above 0.05. The alarm threshold aims at
  exactly 0.05, so it was not changed after seeing this.

## G8: stable features against all new features (500 labels)

Mean macro-F1 change: -0.004. Above 0.01 in 3 of 12 runs. **Not met:** choosing features did not help.

## Why this is weaker evidence than it looks
- The 500 labels and the test flows come from the same capture, minutes apart. This favours the 500-label setups.
- CIC Friday attacks are mostly repetitive scans and floods, which are easy to detect.
- UNSW and CIC captures store different link headers. The header length is subtracted, but small differences can remain.
- The host-behaviour counts may partly learn the layout of each lab.
- The old features here come from the new extractor, so these numbers cannot be compared with the paper's.
