# G5, G6 and G11: final report of the exploratory study

**None of the three cross-dataset claims meets its limits.** No earlier gap status changes. Every flow used here had been open to earlier studies, so even a pass would not have been a confirmation.

| Gap | Question | Result | Status |
|---|---|---|---|
| G5 | Do explanation signals reveal wrong decisions on a new network? | All limits met in 1 of 12 cases; 18 of 36 single gates | EXPLORATORY_UNSUPPORTED |
| G6 | Can half the explanation time be saved while 80% of wrong decisions are explained? | 6 of 12 cases, 1 of them only through timing noise | EXPLORATORY_UNSUPPORTED |
| G11 | Does V-REx help beyond the same labels? | UNSW to CIC +0.064, CIC to UNSW -0.022 macro-F1 | EXPLORATORY_UNSUPPORTED; supported in one direction only |

Independently validated: none.

## What was done

Two directions, three seeds, LightGBM and the network. Target flows were split into groups of near-identical flows: 2,000 to fit, 5,000 without labels, 2,000 to calibrate and 20,000 to evaluate (2,000 of them for G6, because of the timing). No connection group is in two of the parts fit, calibration and evaluation. The parts are not split by time.

| stage | expected | completed | failed | infeasible | missing |
|---|---|---|---|---|---|
| g11 | 168 | 168 | 0 | 0 | 0 |
| g5 | 12 | 12 | 0 | 0 | 0 |
| g6 | 12 | 12 | 0 | 0 | 0 |

## Where to look

- Why each gap failed: `g5/failure_analysis.md`, `g6/failure_analysis.md`, `g11/failure_analysis.md`
- Every gate: `reports/GAP_ACCEPTANCE_MATRIX.csv`
- What to do next: `reports/ROOT_CAUSE_AND_RECOVERY_PLAN.md`
- Figures: `g6/budget_coverage.png`, `g6/time_coverage.png`
- Networks: `models/`, listed with hashes in `g11/checkpoints/index.csv`

## Commands

| Command | Exit code |
|---|---|
| `python scripts/run_xids_improve.py --stage preflight` | 0 |
| `python scripts/run_xids_improve.py --stage smoke` | 0 |
| `python scripts/run_xids_improve.py --stage g5 --workers 5` | 0 |
| `python scripts/run_xids_improve.py --stage g11 --workers 5` | 0 |
| `python scripts/run_xids_improve.py --stage g6 --workers 5` (always one at a time) | 0 |
| `python scripts/run_xids_improve.py --stage report` | 1 at the first call, which writes the tables and stops until the tests are recorded; then 0 |

| files | passed | failed | skipped | exit_code |
|---|---|---|---|---|
| test_xids.py | 35 | 0 | 0 | 0 |
| test_xids_adapt.py, test_xids_gaps.py, test_xids_gaps_v2.py | 18 | 0 | 0 | 0 |
| test_xids_final.py, test_xids_completion.py | 15 | 0 | 0 | 0 |
| recovery | 15 | 0 | 0 | 0 |
| test_xids_improve.py (new) | 17 | 0 | 0 | 0 |

267 locked files were compared with their hashes: 0 changed.

## Limits

- No untouched data is left, and three seeds of two datasets are not independent evidence. For that reason there are no p-values.
- 1 G6 pass is not credible, and all G6 times are less certain than five repeats suggest.
- The evaluation flows contain many near-identical flows, above all in UNSW. Intervals resample groups of these flows, not networks or days.
- 500 extra target labels set the G11 threshold. A budget of "250 labels" therefore costs 750.
