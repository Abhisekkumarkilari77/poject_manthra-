# QACS-IDS implementation plan for Gaps 1–3

15 December 2026 · Proposed follow-up to the six-direction V3 analysis

## 1. What needs to change

The existing runs cover six transfer directions with seeds 11, 22 and 42. Start with the saved models and matched controls. Train a new model only for a separately labelled follow-up. The first deliverable is a defensible verdict for each question, including a negative or inconclusive result where warranted.

| Gap | Finding from the current files | First change |
|---|---|---|
| 1 · Cross-dataset transfer | The registered claim asks whether performance differs. The V3 test uses a one-sided alternative. Source-level aggregation also mixes controls from different fitted models. | Reconstruct 18 exact pairs, average their differences within direction and run the two-sided test. |
| 2 · Risk fusion | The ablation table contains four coverage levels, but the statistical loop uses 80% only and compares A7 with A1 and A2, leaving out A3. | Rebuild the full 3 × 4 comparison grid and check how ties affect the rankings. |
| 3 · Selective prediction | The six-direction analysis compares against random and confidence ranking. The registered comparator is the unrestricted random forest (RF). | Add the 100% RF comparison for both registered endpoints. Retain matched-coverage rankings as secondary comparisons. |

Read [the hypothesis definitions](../../docs/hypotheses.yaml), [Gap 1 code](gap1/run_v3_gap1.py), [Gap 2 code](gap2/run_v3_gap2.py) and [Gap 3 extension](gap3_ext/run_v3_gap3_ext.py) together. The project has already seen these outcomes. Label the work a corrected retrospective analysis. Reserve claims of prospective confirmation for fresh data.

## 2. Freeze inputs before calculation

Create the proposed directory `results/v4/reassessment/` with `protocol.yaml`, `manifests/`, `tables/`, `figures/`, `tests/` and a single entry point `run.py`. Keep all new outputs there. Preserve the original V3 reports, archived controls, 164 protected files and historical hypothesis table. Do not overwrite the prior release to make its results agree with the follow-up.

1. In `inventory.py`, enumerate the exact Cartesian product of E1–E6 and the three seeds. Use [the V3 loader](common_v3_loader.py) for read-only replay. For E1/E3 verify sealed manifests. For E2/E4/E5/E6 hash the saved model, calibrator, preprocessor, domain reference, policy, split reconstruction inputs, cached arrays, metrics and leakage audit. Flag any missing historical hash as a new snapshot, never as proof of historical integrity.
2. Record the source and target cohort digests, feature order, labels, group IDs, split sizes, tree count, classification threshold and model identity for every run. Verify 200 fitted trees and row- and group-disjoint source partitions. Reproduce the saved within-source and target metrics before using reconstructed splits. If a match fails, stop that comparison and identify the broken key.
3. Verify the [ToN-IoT recovery evidence](gap1/recovery.json) and [mapping](gap1/feature_mapping_v3.yaml). Use the 23 verified processed network files. Record the 200,000-row sample separately from the 22,339,021-row population. The recovered network subset does not establish integrity of the entire original ZIP.
4. Save `manifests/inputs.json`, `tables/run_inventory.csv` and `tables/split_checks.csv`. Include software versions, random seeds, file hashes, split roles, source-to-target directions and any reused models or observations. Hash protected inputs again after evaluation.
5. Freeze the endpoint definitions, effect signs, test families, minimum practically useful improvements, maximum acceptable loss of automatic attack recall and operational review budget. The original hypotheses do not specify numerical practical margins. Obtain them from deployment requirements or report the observed effects without inventing a pass threshold.

**Acceptance check.** There must be 18 uniquely matched run/direction records and no unexplained identity, leakage, threshold or metric discrepancies. The 18 rows need not represent 18 distinct forests or independent observations.

## 3. Gap 1 — correct the statistical comparison

### Rebuild the pairs in `gap1_transfer.py`

| Direction | Source → target | Matched within-source control |
|---|---|---|
| E1 | CIC → UNSW | `WITHIN_E1` from the same sealed E1 model and seed |
| E2 | CIC → ToN | `gap1/runs/E2_s<seed>/metrics.json` → `within_row` |
| E3 | UNSW → CIC | `WITHIN_E3` from the same sealed E3 model and seed |
| E4 | UNSW → ToN | Corresponding E4 model’s `within_row` |
| E5 | ToN → CIC | Corresponding E5 model’s `within_row` |
| E6 | ToN → UNSW | Corresponding E6 model’s `within_row` |

Use [the 18 target rows](gap1/tables/gap1_6dir_results.csv) and [the existing controls](gap1/tables/gap1_within_results.csv). Avoid joining on source and seed alone. The saved control table contains 15 rows. A dictionary keyed only by source and seed can silently replace entries. For example, the CIC control at seed 11 has macro-F1 0.84016 for E1 and 0.87087 for E2.

1. Calculate paired differences as target macro-F1 minus matched source macro-F1 for each seed. Average the three differences within each direction. Weight directions equally.
2. Test the six direction means using the exact two-sided paired Wilcoxon signed-rank test. For the observed six distinct, nonzero absolute differences, independently enumerate all 64 sign assignments as a regression test. Define handling of zeros and ties before any follow-up.
3. Report the raw p-value, Holm-adjusted p-value in the declared family, signed effects, mean, median and all six direction differences. Retain the original one-sided test only as a labelled sensitivity comparison. Preserve the historical test family as a separate reproduction if its membership differs. The 18-run test is exploratory because of reused cohorts.
4. Report a leave-one-direction-out range to show influence and a shared-source sensitivity analysis. Reuse of datasets in opposite directions limits the independence of the six differences. Do not interpret the directional test as proof about six independent networks.

### Read-only reference calculation from the saved metrics

| Direction | Within macro-F1 | Cross macro-F1 | Change in percentage points |
|---|---:|---:|---:|
| E1 | 0.8454 | 0.4485 | −39.69 |
| E2 | 0.8671 | 0.1039 | −76.32 |
| E3 | 0.3822 | 0.4346 | +5.23 |
| E4 | 0.3822 | 0.0372 | −34.50 |
| E5 | 0.6123 | 0.5316 | −8.07 |
| E6 | 0.6123 | 0.3608 | −25.15 |

The mean change is −29.75 percentage points. Five directions deteriorated. The signed-rank statistic is 1 and the two-sided raw p-value is 0.0625. Holm adjustment cannot lower this value. H1 therefore fails the registered 5% significance criterion. Report the large observed change and its uncertainty together. This result does not establish equivalence.

**Outputs.** `h1_pairs.csv` (18 rows), `h1_directions.csv` (6 rows), `h1_tests.csv` and `transfer_effects.png`. Close the correction when the exact pairing, effect signs and test agree with independent recomputation.

## 4. Gap 2 — test the complete risk-fusion claim

### Diagnose each signal in `gap2_fusion.py`

1. For each run and split, report missingness, unique values, zero frequency, variance and tie frequency for uncertainty U, domain distance D and rule violations V. Record learned weights. Count hard exclusions separately. Check whether V is constant on eligible rows. If so, A3 supplies no ordering information on those rows.
2. Reproduce [the V3 ablations](gap2/tables/ablation_6dir.csv) for A1–A7 and group-weighted logistic fusion. Verify 18 runs × 8 methods × 4 coverages × 3 protocols = 1,728 unique rows. Keep actual coverage and requested coverage in separate fields.
3. Compare A7 against A1 (U), A2 (D) and A3 (V) at 50%, 70%, 80% and 90% coverage. Use exact matched target counts for the comparable-coverage question. Select the lowest-risk eligible rows up to the floor of total rows times requested coverage. Report insufficient eligible rows explicitly. Keep source-frozen and unlabelled target-quantile policies separate.
4. The current stable sort breaks ties using input order. Reproduce that result, then use a fixed, label-independent tie key shared by all arms, derived from cohort ID, original row ID and seed. Repeat with alternate deterministic keys as sensitivity checks. If V is constant, label its result as a tie-order control. Never infer predictive value from arbitrary ordering.
5. Use baseline error minus A7 error, so positive means improvement. Average differences within each direction before testing. Report all 12 primary contrasts, raw and adjusted p-values, effect sizes, ties and unavailable comparisons. Retain the existing 28-comparison analysis and whole-curve risk/coverage measurements as separate secondary evidence.

### What the current table suggests

These are descriptive means over the 18 runs under V3 fixed ranking before the tie audit. Lower accepted error is better.

| Coverage | U alone | D alone | V alone | A7 combined |
|---|---:|---:|---:|---:|
| 50% | 59.03% | 57.58% | 57.09% | 58.51% |
| 70% | 56.97% | 58.63% | 59.88% | 56.47% |
| 80% | 57.85% | 58.51% | 61.30% | 57.42% |
| 90% | 58.27% | 58.39% | 59.58% | 57.80% |

At 80% the combined score improves on U by roughly 0.43 percentage points. At 50% it performs worse than D. The current results do not justify universal superiority.

### Optional model improvement after reproducing the baseline

Run a separately named candidate using U and D, with hard validity checks retained. Compare against the existing group-weighted logistic method. Standardise features and fit any fusion model only on source data. Select hyperparameters through grouped source validation. Freeze them before target scoring. Inspect calibration by predicted class, particularly where the classification cutoff is far from 0.5. Keep the original A7 result visible even if the new candidate performs better.

**Outputs.** `signal_diagnostics.csv`, `ablation_replay.csv`, `h2_primary_12.csv`, `tie_sensitivity.csv`, `h2_secondary.csv` and a risk–coverage figure. A complete negative result closes the experiment. A new model needs its own claim and independent evaluation.

## 5. Gap 3 — measure errors, missed attacks and review workload

### Implement `gap3_selection.py`

1. Score every target row once with the original frozen forest. Reconstruct the ungated baseline at 100% coverage with the original classification threshold. Its error is one minus accuracy. Its false-positive rate (FPR) uses all benign flows. Preserve all-row, accepted-row and attack-only denominators separately.
2. Replay the original QACS policy at 70%, 80% and 90% coverage for all 18 runs. Save masks keyed by cohort and row ID. Verify the expected count and exclude hard-invalid rows from automatic decisions. Preserve the original frozen-threshold results and unlabelled target-quantile results separately.
3. Compare accepted error and accepted FPR against the ungated RF for each coverage, giving six registered-endpoint contrasts. This answers whether allowing referrals helps. Compare QACS with random referral and confidence ranking at identical workload as a separate analysis of whether the ranking adds value. Reproduce the existing 72-test family without reclassifying it as the registered RF comparison.
4. Record automatic alerts, attacks sent for inspection and attacks automatically accepted as benign. Together they must equal the number of attacks. Report accepted attack recall, automatic detections divided by all attacks, accepted FPR, overall FPR, coverage, review volume and accepted error. If a denominator is zero, return undefined with a reason. Never count an inspection as a resolved attack.
5. Report paired direction-level effects and uncertainty. For conditional within-cohort intervals, resample identical feature groups together across compared methods and all seeds sharing a target. Label these as conditional intervals. They cannot quantify between-network uncertainty. Apply the registered decision jointly to both endpoints and show attack-recall trade-offs.

### Why this matters

Read-only means from [the saved coverage table](gap3_ext/tables/coverage_6dir.csv) and the six-direction target table give these preliminary comparisons. Reconcile the underlying row IDs and masks before publication.

| Policy | Error among accepted rows | FPR among accepted benign rows | Automatic detections / all attacks |
|---|---:|---:|---:|
| RF, 100% | 58.32% | 9.71% | 12.21% |
| QACS, 70% | 56.00% | 9.95% | 8.51% |
| QACS, 80% | 56.77% | 9.83% | 9.72% |
| QACS, 90% | 57.43% | 9.72% | 10.84% |

At 80% coverage, accepted error falls by about 1.55 points, accepted FPR rises by about 0.12 points and automatic attack detection falls by about 2.50 points. Investigate where referral sends correct detections to review. Treat H3 as unresolved unless the paired tests support both endpoints.

### Separate E3 follow-up

Reproduce the existing class-balanced histogram gradient boosting study. Accepted attack recall reached 2.33%–16.94% across seeds at 80% coverage, alongside accepted FPR of 18.8%–31.3%. Compare the frozen RF and candidate using identical partitions and workloads. Choose any revised decision thresholds on source selection only. Report a candidate as useful only against previously documented workload, false-alarm and detection requirements. A successful candidate does not retroactively change the original RF verdict.

**Outputs.** `h3_rf_baseline.csv`, `h3_primary_6.csv`, `matched_workload.csv`, `attack_dispositions.csv`, `e3_candidate.csv`, indexed masks and a workload-versus-missed-attacks plot.

## 6. Check statistical feasibility before collecting more data

With six independent nonzero differences there are only 64 possible sign assignments. Even when all point in the same direction, the smallest attainable exact one-sided signed-rank p-value is 1/64 = 0.015625. Two-sided it is 2/64 = 0.03125. The first Holm thresholds for 12 and six tests are 0.00417 and 0.00833, respectively. Thus the proposed H2 and H3 families cannot produce a rejection from six direction means under those exact tests. Dependencies between directions further limit interpretation.

* Complete the analyses for transparency. Do not change the tail, select only favourable coverage levels, count seeds as independent networks or drop comparisons after seeing results.
* Before a new study, specify the primary endpoint, review capacity, minimum useful effect and allowed FPR increase. Simulate power at the independent capture or site level with the intended multiplicity correction, correlation and realistic ties. Nine independent nonzero pairs for 12 one-sided tests and eight for six are theoretical lower bounds for any rejection. They are not sample-size recommendations.
* Obtain new, independently collected site or time cohorts with documented separation, comparable units and labels. Keep one untouched confirmation set. Repeated seeds, duplicate groups and extra rows from a shared capture cannot supply independent replication.

## 7. Verification and release

Add tests in the new directory for swapped control IDs, duplicate keys, wrong model hashes, changed features, reused target labels during fitting, exact two-sided H1 p-values, Holm ordering, constant V, tied rankings after row shuffling, insufficient eligibility, zero benign denominators, missed-attack accounting, missing baselines and deterministic reruns. Ensure every output states its denominator, population and role.

The following commands describe the proposed interface after implementation.

```powershell
python -B results/v4/reassessment/run.py --stage inventory
python -B results/v4/reassessment/run.py --stage gap1
python -B results/v4/reassessment/run.py --stage gap2
python -B results/v4/reassessment/run.py --stage gap3
python -B -m unittest discover -s results/v4/reassessment/tests -v
python -B -m pytest -q -p no:cacheprovider
python -B results/v4/reassessment/run.py --stage verify
```

Produce a versioned outcome table containing the original claim, comparator, registered and actual tests, counts, effect, interval, adjusted p-value, decision, limitations and evidence path. Include a list of differences from V3. Keep H4–H8 outside the reassessment. Only after checks pass, synchronise the README, notebook, paper and presentation with the corrected version and distinguish older study scopes.

**Completion standard.** The analysis is complete when every planned comparison is traceable and reproducible or has a documented reason it cannot be estimated. The project can report an unsupported or inconclusive hypothesis as a valid scientific result.
