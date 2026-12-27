# Phase 1: reproducibility report

27 December 2026. Code: `research/phase1_audit/audit.py`.

**The final study can be reproduced on this computer, with one condition: XGBoost and logistic regression must be trained with one thread.**

## Results

| Check | Result | File |
|---|---|---|
| Feature definitions | All 13 formulas, written again independently, match on every flow. No missing values. | `feature_contract.csv` |
| Preprocessing | CIC-IDS2017 and UNSW-NB15 rebuilt from the raw archives: flow tables, labels, families and row counts identical | `rebuild.csv` |
| Flow selection | 40,000 training and 40,000 final flows in every seed, no repeated row | `dataset_audit.csv` |
| Group separation | 0 signature groups shared between parts, 0 held-out rows in development | `dataset_audit.csv` |
| Near copies | No exact copies. 70% (CIC) and 92% (UNSW) of final flows equal a training flow in everything but duration. | `duplicate_analysis.csv` |
| Six-seed models | 216 of 216 frozen detectors reproduced: same thresholds and same decisions on development and final flows. 192 with the original settings, 24 only with one thread. | `refit.csv`, `refit_one_thread.csv` |
| 24-step search | 24 steps are made, every change is allowed, and no flow is made easier to detect | `search_check.csv` |
| Pass marks | 55 of 55 original and revised criteria give the same value and verdict when recalculated | `criteria_check.csv` |
| Seed-level results | Every metric per seed in one table | `seed_results.csv` |

## What needs care

1. **Thread count.** The configuration asks for 2 threads for XGBoost. With 2 threads, up to 3,704 of 40,000 decisions differ from the frozen model (UNSW-trained, seed 22, scored on CIC). With 1 thread none differ. The saved results were evidently made with 1 thread, but the study does not record this. XGBoost and logistic regression are comparators and feed the disagreement signal; the networks and LightGBM are not affected.
2. **Near copies.** Splitting by signature group removes exact copies only. Results without near copies must be shown next to the main ones.
3. **The six seeds are not six independent tests.** Their final flows overlap: 189,863 different CIC flows and 178,365 different UNSW flows in 240,000 draws each. Intervals over seeds describe training and sampling variation, not new networks.
4. **Eight of 13 features point to attack in one network and to normal traffic in the other** (open flows). This is a property of the data, not an error, and it is the main obstacle for G1 and G8.
5. **The 24-step search is weaker than a longer one.** On development attacks, a ten times longer search against the hardened network lowers detection by up to 11 points on UNSW (86.3% to 75.0%, seed 101) and up to 2 points on CIC. The G9 result holds for the tested budget of 200 queries only.

## What was not done

- The final test labels were not used to score any model. The retrained detectors make the same decisions on the final flows, so the saved final scores follow if the saved labels are the same. The rebuild wrote temporary label files and compared their hashes with the locked ones: identical.
- The evaluation of the revised claims (completion study) was recalculated from its saved per-seed tables. Its models were not trained again.
- Everything ran on the same computer and package versions. Another computer was not tried.

## How to run

    python research/phase1_audit/audit.py build
    python research/phase1_audit/audit.py refit
    python research/phase1_audit/audit.py one_thread
    python research/phase1_audit/audit.py check
