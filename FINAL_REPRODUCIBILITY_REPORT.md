# Final reproducibility report

## Order of work, from Git

| Commit | Time | Change |
| --- | --- | --- |
| 99e4d08 | 2026-12-25 08:54 | Add pre-declared final protocol and code for G5, G9 and G11 |
| d9b72c7 | 2026-12-25 09:05 | Correct G2 and G8 status and wrong G4, G6 and G9 figures |
| 8e38421 | 2026-12-25 09:05 | Add final analysis code before the holdout is opened |
| fa7556a | 2026-12-25 09:15 | Record that G2 also fails its locked comparison on new seeds |
| 311315d | 2026-12-25 09:32 | Record development results and add longer-training controls before freezing |
| 05328d4 | 2026-12-25 09:47 | Freeze final models, thresholds and lock before opening the holdout |
| b9d5742 | 2026-12-25 10:13 | Record final holdout results: G9 passes, G5 and G11 fail |
| 7dee05f | 2026-12-25 10:28 | Add final audit, stress test, report and paper scripts |
| 019adbd | 2026-12-25 10:28 | Add final models, logs, figures and exploratory checks |
| 0bef63e | 2026-12-25 10:28 | Keep the result tables behind the G1, G2, G6 and G8 statuses |
| d841239 | 2026-12-25 10:28 | Add final gap matrix, reports, status and provisional paper |
| f9f2447 | 2026-12-25 10:28 | Store locked source files with their exact bytes |
| 808479a | 2026-12-25 10:46 | Disclose the datasets used in earlier project versions in the paper |
| 9e7ee01 | 2026-12-25 11:24 | Declare completion study rules, code and open-data development before testing |
| 2906f2d | 2026-12-25 12:00 | Lock completion study predictions before opening the reserve labels |
| cc0d938 | 2026-12-25 12:05 | Describe the project as a completed two-dataset study |
| cfd083a | 2026-12-25 12:05 | Record completion study results: G5, G6 and G11 revised claims pass, G1, G2, G8 and G10 do not |
| 8d02d27 | 2026-12-25 12:07 | Report revised claims next to the original gap results |

The protocol was committed before any run. Models, thresholds and hashes were committed before the final labels were read.

## Steps

```
python scripts/run_xids_final.py develop      # 132 candidate fits, development flows only
python scripts/run_xids_final.py freeze       # selection, six seeds, thresholds, lock
python scripts/run_xids_final.py evaluate     # refuses to run a second time
python scripts/analyse_xids_final.py          # verdicts and statistics
python scripts/stress_xids_final.py           # exploratory grid attack
python scripts/audit_xids_final.py            # integrity and leakage
python scripts/figures_xids_final.py
python scripts/gaps_xids.py
python scripts/write_xids_final_reports.py
```

## Data

| | CIC-IDS2017 | UNSW-NB15 |
|---|---|---|
| Flows | 2,114,796 | 1,653,775 |
| Set-aside flows | 424,253 | 330,853 |
| Set-aside flows found in development | 0 | 0 |

- Each run uses 40,000 training, 20,000 validation, 20,000 development and 40,000 final flows. Flows with the same signature never cross these parts.
- Set-aside labels were masked during development, and training stops if a masked label reaches it.

## Integrity

- Locked files changed: 0 of 22 in the final lock, and 0 of 49 in the three older locks.
- Tests: 61 passed in `tests/xids`. `tests/hybrid` holds no tests.
- `.gitattributes` now stops Git from changing line endings in locked files.

## Baseline reproduction

- With default options the new training code gives the same margins as the old network (tested, tolerance 1e-6).
- Retraining the locked recipe for CIC, seed 11, gave the same probabilities for five models. The model files themselves are not identical byte for byte. The other five retrainings were not compared.

## Backups in `results/xids`

| Folder | State |
|---|---|
| `backup_v3_before_final_2026-12-25` | Matches the lock file. Has SHA-256 sums |
| `backup_before_g11_2026-12-24` | Matches the lock file |
| `backup_before_retrain_2026-12-24` | **Mixed.** Copied while a training run was replacing files. Kept as history; do not restore from it |

These folders are on this computer only and are not in Git.

## Software

Python 3.11.9, numpy 2.0.2, pandas 3.1.1, scipy 1.17.1, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.2.0, torch 2.15.0. Windows, CPU only.
