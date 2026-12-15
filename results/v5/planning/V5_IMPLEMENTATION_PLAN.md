# QACS-IDS V5 implementation plan for Gaps 1–3

**15 December 2026 · Planning draft · V3 and V4 remain historical baselines**

[Draft experiment settings](protocol.draft.yaml) · [Source threshold audit](source_threshold_audit.csv) · [V4 report](../../v4/reassessment/README.md) · [Original hypotheses](../../../docs/hypotheses.yaml)

## First decision

Start with a six-feature replay of the 18 existing runs. Correct the risk-calibration call, then test a source-selected decision threshold while keeping every tree and probability calibrator fixed. This first comparison isolates how much recall the current classifier can recover. Start checking potential independent captures in parallel. Additional model training comes after the replay passes.

The main V5 question is whether a new pipeline can **automatically detect more attacks at a comparable review workload while keeping false positives within a declared limit**. The original H1 asks whether performance changes across networks. A large deterioration could support that hypothesis and still be undesirable. Treat improvement over V4 as a separate question.

## Evidence to preserve

The [V4 inventory](../../v4/reassessment/tables/run_inventory.csv) contains six directions, three seeds, twelve distinct forest hashes and four target sample digests. All 18 saved forests already use balanced class weights, 200 trees, depth 20, minimum leaf size 2 and square-root feature sampling. Simply enabling class balancing would repeat the baseline.

| Policy, averaged over 18 runs | Automatic coverage | Accepted error | Accepted FPR | Automatic attack recall |
|---|---:|---:|---:|---:|
| Ungated frozen forest | 100% | 58.32% | 9.71% | 12.21% |
| Historical QACS | 80% | 56.77% | 9.83% | 9.72% |
| QACS with corrected source calibration | 80% | 57.35% | 11.91% | 11.40% |

Use the [ungated and historical summaries](../../v4/reassessment/tables/workload_summary.csv) and [corrected policy rows](../../v4/reassessment/tables/h3_policy_sensitivity.csv) for regression checks. The 12.21% figure applies to unrestricted classification. Use 11.40% for an initial, descriptive comparison at 80% coverage with the corrected historical policy. Recompute every paired baseline on exactly the same rows as its candidate.

| Direction | Source → target | Ungated attack recall | Ungated false-positive rate | Main diagnostic |
|---|---|---:|---:|---|
| E1 | CIC → UNSW | 15.14% | 3.37% | Variation across seeds and referrals |
| E2 | CIC → ToN | 7.18% | 1.04% | Large drop in target macro-F1 |
| E3 | UNSW → CIC | 0.26% | 5.14% | Very few automatic detections |
| E4 | UNSW → ToN | 0.31% | 2.22% | Very few automatic detections |
| E5 | ToN → CIC | 39.65% | 28.95% | High false-positive burden |
| E6 | ToN → UNSW | 10.74% | 17.53% | High false-positive burden |

Values come from the [ungated per-run counts](../../v4/reassessment/tables/h3_rf_baseline.csv), averaged over seeds before rounding. Investigate the UNSW source first because E3 and E4 share the same three forest files and transfer poorly to both targets. Report E5 and E6 separately so an increase in false alarms remains visible.

## Proposed workspace and experiment rules

Keep planning files here. Create the following paths under `results/v5/` during implementation. Import shared project utilities read-only. Keep the [historical outcome table](../../tables/hypotheses_outcome.csv), V3, V4 and protected files unchanged.

| Proposed path | Responsibility |
|---|---|
| `run.py`, `protocol.yaml` | Stage selection, resolved settings, experiment identity and execution log |
| `inventory.py`, `calibration.py` | Verify inputs, assign split roles and fit source-only calibration |
| `features.py`, `feature_mapping_v5.yaml` | Schema checks, units, feature construction and exclusions |
| `classifiers.py`, `fusion.py`, `referral.py` | Classifier comparison, risk scoring and referral policy |
| `cohorts.py`, `statistics_v5.py`, `verify.py` | Independent-site registry, paired inference and release checks |
| `runs/<protocol_hash>/<source_digest>/<seed>/<arm>/` | Fitted artifacts, split positions, checksums and decision thresholds |
| `evaluations/<run_id>/<target_digest>/` | Row IDs, predictions, decision masks, counts and audit logs |
| `tests/`, `tables/`, `figures/`, `manifests/`, `publication/` | Regression tests, evidence and versioned deliverables |

1. Verify the [V4 checksum manifest](../../v4/reassessment/manifests/verification.json) and snapshot the original inputs. Include feature order, split indices, software versions, code hashes and random seeds in each run identity. Reuse a fitted artifact only when its complete training identity matches. E1 and E2 have different CIC source samples. A key containing only dataset name and seed is insufficient.
2. Reuse the exact source partitions for the first comparisons. Check train, calibration, selection and final validation for row and duplicate-group separation. The intended proportions are 60/10/10/20. Store actual sizes. Use [V4 split checks](../../v4/reassessment/tables/split_checks.csv) as the reference.
3. Fit preprocessing, the classifier and domain reference on source training only. Fit probability calibration on source calibration. Choose decision thresholds, fusion and referral parameters using grouped source selection folds. Reserve source final validation for evaluation. V4 source holdouts and all six historical directions have already been examined. Treat subsequent results on them as retrospective.
4. Separate fitting from evaluation. Generate and hash predictions and masks before joining target labels. Use thresholds fixed on the source for an operational evaluation. Report fixed-count target rankings and unlabelled target quantiles in separate tables. Both require a batch of target scores.
5. Write checkpoints atomically. Resume only verified checkpoints with matching input, code and settings hashes. A changed input invalidates dependent results. Missing or failed comparisons stay visible with reasons.

## Phase 1 · Prevent calibration errors and establish the corrected reference

**First code change.** Add a keyword-only wrapper in `calibration.py`. The [V3 ToN-IoT trainer](../../v3/gap1/run_v3_gap1.py) and [V3 E3 follow-up](../../v3/gap3_ext/run_v3_gap3_ext.py) reversed the meanings of two Boolean arguments. The [shared function](../../../src/defense/risk_fusion.py) expects hard-invalid flags before correctness. Follow the [V4 corrected call](../../v4/reassessment/gap2_fusion.py).

- Accept a validated source-selection split, aligned signals, raw validator output, predicted labels and row IDs. Compute correctness internally against the selected split's labels. Reject role, shape, dtype, order, provenance and finite-value mismatches. Avoid exposing two interchangeable Boolean arguments to V5 callers.
- Call the existing function with explicit `hard=validator_output.hard_invalid`, `correct=(predicted_label == split.y)` and `s_val=split`. Use the same wrapper for forests and boosting. Test the argument names and values with a fixture in which correctness and invalidity differ. Include a valid incorrect row and an invalid correctly classified row.
- Preserve the historical cutoff and reproduce all 18 corrected source calibrations before experimenting. Recreate the V4 tie keys for this check. Compare learned weights, thresholds, risk variation and the 54 corrected masks at 70%, 80% and 90%. Compare masks exactly and numeric metrics within a declared tolerance of 1e−10 under the pinned environment.
- Confirm that changing referral weights alone leaves probabilities, class labels and ungated predictions unchanged. Inspect every constant score. If all valid rows tie, label the arm a tie-order control and exclude it from claims about risk discrimination.

**Deliverables.** `baseline_replay.csv`, `calibration_audit.csv`, `mask_parity.csv`, `tests/test_calibration.py`. Proceed after all historical differences are reconciled. The [V4 audit](../../v4/reassessment/tables/calibration_audit.csv) identified twelve constant historical rankings.

## Phase 2 · Test additional features without changing the comparison population

| Feature set | Implementation | Admission condition |
|---|---|---|
| F6 | Duration, forward and backward packet counts, total packets, packet rate and packet ratio | Match V4 values, units, order and row IDs |
| F11 | Add packet asymmetry, forward and backward packet fractions, log total packets and log duration using the existing [extended mapping](../../../src/data/feature_mapping.py) | Recompute from the same three primitive measurements. Test zero totals, invalid duration, infinities and source-only imputation |
| F11 plus protocol | Map verified protocol codes into a shared vocabulary and keep an explicit unknown category | Certify row alignment and protocol semantics for all three datasets first |
| Directional byte features | Compare available counters, direction conventions and measurement layers | Require documented equivalence or a validated conversion. Exclude unresolved fields |

The [V3 mapping](../../v3/gap1/feature_mapping_v3.yaml) leaves bytes and CIC protocol unverified. F11 adds transformations of existing information. Check whether correlated columns distort nearest-neighbour distance. Keep the original six-feature domain score fixed in the first representation comparison.

**Local data opportunity.** The eight CSVs in `Data_sets/GeneratedLabelledFlows.zip` contain `Protocol`. Their eight basenames match the existing CIC archive, which lacks that field. Both selected UNSW CSVs and all 23 verified ToN-IoT network members expose `proto`. Matching names alone cannot establish row identity.

1. Verify archive integrity and member hashes. Strip header whitespace and resolve duplicate column names explicitly. Reconstruct member-level row positions from the original sampling process, then compare the shared numeric fields in the same order. Check ambiguous duplicate groups separately. Never join on labels, IP addresses or six-feature values alone.
2. If exact alignment fails, keep F6 and F11 as the main comparison. A separately reconstructed cohort can support a paired protocol study only after refitting its own F6 control. Report attrition and keep it separate from V4.
3. Keep identifiers, timestamps, raw addresses, labels and dataset identifiers out of model inputs. Track ToN-IoT payload and IP byte counters separately. Use the [recovered network-only configuration](../../v3/gap1/network_only.yaml) for ToN-IoT. Its original distribution remains incomplete.

**Deliverables.** `feature_contract.csv`, `row_alignment.csv`, `feature_quality.csv`, `feature_exclusions.csv`. If a new field cannot be verified, record the rejection and continue on the verified feature sets.

## Phase 3 · Improve the base classifier before optimizing referral

**Run R0 versus R1 immediately after Phase 1.** This comparison can proceed while Phase 2 checks the extra columns. The [source-only audit](source_threshold_audit.csv) grouped the 18 runs by source digest and seed, verified matching forest hashes and source scores, swept each distinct probability with ties intact, and counted the largest possible true-positive total under a 5% source false-positive cap. Six of twelve source-model combinations allowed a higher recall. Two gains were below 0.04 percentage points. The largest possible gain was 7.64 points on ToN-IoT seed 42. These are in-sample selection diagnostics. No new target performance was measured.

| Arm | Model and features | Cutoff | Paired comparison |
|---|---|---|---|
| R0 | Saved balanced 200-tree forest, F6 | Historical | Ungated reference |
| R1 | Same forest and calibrated probabilities, F6 | Maximize source recall at the cap | R1 minus R0 isolates threshold choice |
| R2 | Refit the same forest configuration, F11 | Same rule as R1 | R2 minus R1 isolates added transformations |
| R3 | Balanced histogram gradient boosting, F6 | Same rule as R1 | R3 minus R1 changes classifier family |
| R4 | Balanced histogram gradient boosting, F11 | Same rule as R1 | R4 minus R3 tests features and R4 minus R2 tests model family |

1. Check the source selection ROC and precision-recall curves, probability histograms by class and the number of distinct probability values. Preserve the original probabilities for R0/R1. Use isotonic calibration on the source calibration partition for refitted arms.
2. Enumerate unique cutoffs with the production rule `probability >= cutoff`. Preserve tied groups. Among cutoffs at or below 5% source FPR, maximize recall, then prefer lower FPR, higher macro-F1 and the higher cutoff. If no nontrivial rule is feasible, record the failure and report the all-negative reference separately. Never relax the cap using target outcomes.
3. For boosting, start from the [V4 candidate](../../v4/reassessment/candidate.py) with 150 iterations, depth 8 and learning rate 0.08. Compute inverse-prevalence weights from the training partition only. Disable automatic row-level early stopping for the new arm to preserve group boundaries. Keep the original E3 replication separate.
4. Compare candidates on the same three grouped folds of source selection. Estimate thresholds on each fold's training groups, score held-out groups and pool the out-of-fold counts. Fit one final threshold on the full selection partition after choosing an arm. If comparing full downstream pipelines, nest their selection inside the training folds or reserve disjoint groups for policy selection. Preserve each original final-validation partition.
5. For each eligible arm report counts, both classes' precision and recall, macro-F1, attack PR-AUC, Brier score, calibration by predicted class, and the worst direction. Choose the candidate using source evidence only. Use target labels for retrospective evaluation after locking each candidate. Keep all arms in the report.

The planned full grid has 5 arms × 18 evaluations = **90 ungated results** before conditional features. R0 and R1 reuse the same fitted forests. R2–R4 require up to 36 distinct final fits if all 12 training identities are reusable per arm. Cross-validation and conditional feature studies are additional work.

**Deliverables.** `source_thresholds.csv`, `classifier_comparison.csv`, `class_calibration.csv`, `selection_log.json` and a recall-versus-FPR plot. Reject claims based only on higher recall. The [E3 follow-up](../../v4/reassessment/tables/e3_candidate.csv) shows why. Corrected boosting at 80% reached mean automatic recall of 9.65% but mean accepted FPR of 32.32%.

## Phase 4 · Establish whether the risk signals add information

Use the same classifier predictions, candidate population, hard-validity mask and workload across ranking methods. First replay the original corrected A7 combination of uncertainty U, domain distance D and rule violations V.

- **U.** Compare normalized entropy with the distance to the actual classification cutoff. An exploratory uncertainty score is `1 − abs(p − cutoff)`. Keep the two variants separate. Several V4 thresholds were at least 0.95, where entropy alone need not reflect decision ambiguity.
- **D.** Keep the original five-neighbour distance, maximum 50,000 source training reference rows and source-only normalization as the control. Diagnose clipping, missing values, duplicates and tied scores. Test changes in distance representation separately from classifier features.
- **V.** Retain the [critical checks](../../../configs/constraints.yaml) as mandatory referrals. Compare reported values against independent measurements only where units and tolerances are documented. A rate recomputed from the same counts and duration cannot independently validate them. Treat unsupported rules as unavailable. If V is constant on eligible source rows, give it no learned contribution in the new model. Still retain the V-only tie control for historical comparisons.
- **Fusion.** Compare corrected A7, standardized group-weighted U+D logistic regression, threshold-margin plus D, and a version with V only if V is validated and variable. Predict the probability that the classifier is wrong. Fit scalers, group weights, model coefficients and any regularization choice inside source folds. Report out-of-fold Brier score and accepted error by predicted class.

For each historical H2 contrast, compare A7 with U alone, D alone and V alone at 50%, 70%, 80% and 90% coverage. Use the same deterministic tie keys across all arms. Build the key from a fixed, label-free baseline cohort digest, original row ID, seed and salt. Repeat with two alternate salts. Record the number of rows tied at the acceptance boundary and any reversals. Preserve all 12 comparisons and keep V5 candidates in a separate table.

**Deliverables.** `signal_diagnostics.csv`, `rule_applicability.csv`, `fusion_ablation.csv`, `tie_sensitivity.csv` and risk–coverage curves. Retain the simpler ranking when additional signals do not improve held-out source results at the chosen workload. Report any result driven by arbitrary tie order.

## Phase 5 · Protect automatic attack recall during referral

For a fixed classifier, a policy that only sends predictions to review cannot create new automatic true positives. The base classifier sets the maximum automatic recall. The policy can reduce how many correct detections it sends away.

1. Start with the existing ungated classifier, corrected A7, random referral, confidence ranking and the selected V5 fusion score. Keep any ranking comparison on the same classifier. For each policy record the classifier decision before review.
2. Add one experimental ranking with priority for referral equal to `estimated_error_probability − λ × I(predicted_attack)`. Higher values receive review first. Test λ in {0, 0.25, 0.50, 1.00} on source groups. Zero recovers ordinary error ranking. A positive value retains more predicted attacks automatically and can increase false positives. Never apply the penalty to bypass mandatory review.
3. At target coverage c, accept exactly `floor(N × c)` eligible rows for matched-count evaluation. Count mandatory referrals against review capacity first. If too few eligible rows remain, report the requested point as infeasible and provide achievable coverage. Keep actual source-frozen operation separate and report its realized review volume.
4. Compare 70%, 80% and 90% workloads. Use 80% as the historical reporting point. Before deployment selection, define the review window, capacity, maximum allowed false alerts and permitted automatic recall loss. Until then publish the non-dominated options and identify the trade-offs. No candidate earns a deployment recommendation from unspecified margins.
5. Require every attack to appear once in the accounting identity below. Compute undefined rates as null with an explicit denominator reason. Retain row-level paired masks for auditing.

```text
All attacks = automatic true positives + referred attacks + automatic false negatives
Automatic attack recall = automatic true positives / all attacks
Accepted attack recall = automatic true positives / accepted attacks
Accepted FPR = automatic false positives / accepted benign flows
Overall automatic FPR = automatic false positives / all benign flows
Accepted error = (automatic false positives + automatic false negatives) / all accepted flows
Review load = referred flows / all flows
```

Report alerts per 1,000 flows, referrals per 1,000 flows and the fraction of originally correct detections sent for review. Compare against both the same classifier without referral and the corrected R0 policy at equal workload. The former measures the cost of deferral. The latter measures progress over V4.

**Deliverables.** `policy_frontier.csv`, `attack_dispositions.csv`, `review_capacity.csv`, `masks/*.npz` and a workload-versus-automatic-recall plot. Every eligible policy must preserve the accounting identity, matched workload and mandatory referrals.

## Phase 6 · Build a genuinely independent confirmation study

Begin the registry while Phase 1 runs. Separate historical benchmarks, development captures and final confirmation sites. A new export of a CIC capture, another seed or a random subset of an existing file cannot supply a new network site.

1. For each proposed capture, record permission for use, anonymized site ID, capture period, network and sensor provenance, flow aggregation settings, units, label source, class counts, overlap checks and artifact hashes. Keep private identifiers out of publications and model inputs.
2. Check whether the site contributed data to training, calibration, method design or previous evaluation. Group repeated windows and sensors from the same site. If a genuinely distinct time period is the independent unit, restrict the claim to temporal transfer and document remaining dependence.
3. Before any confirmation labels are opened, lock one deployable model or a predeclared ensemble, its source selection rule, preprocessing, thresholds, referral settings, comparator and treatment of missing fields. Use the same eligible cohort for both policies. If sites have multiple windows or repeated seeds, aggregate paired differences within site first.
4. Define one candidate comparison in advance. The draft proposes automatic attack recall versus corrected R0 at a common batch workload, with workload and false-positive limits as safeguards. For a streaming deployment use frozen thresholds, record realized load and specify a separate decision rule. Do not interchange these designs after observing results.
5. Record the practical recall gain that warrants a switch, maximum permitted losses, significance level, desired power and site count. Define the minimum benign and attack denominators and exclusions in advance. An empty class makes its corresponding rate undefined. If an independent sample is unavailable, release the retrospective findings with confirmation explicitly pending.

**Deliverables.** `cohort_registry.csv`, `overlap_audit.csv`, `power_design.csv`, `confirmation_protocol.yaml` and `confirmation_lock.json`. Do not count prospective confirmation as complete until the required independent data exist and the locked comparison runs.

## Phase 7 · Statistical verification and publication

| Analysis | Effect and unit | Interpretation |
|---|---|---|
| Original H1 | Target minus same-model source macro-F1, averaged over seeds within direction | One two-sided exact signed-rank test. The [V4 result](../../v4/reassessment/tables/h1_tests.csv) remains descriptive evidence of a decline with p = 0.0625 |
| Original H2 | Single-signal error minus corrected A7 error at identical counts | Twelve one-sided direction comparisons with Holm adjustment |
| Original H3 | Ungated rate minus accepted rate for error and FPR at each workload | Six one-sided direction comparisons with Holm adjustment. Both endpoints must be considered together |
| V5 improvement | Candidate minus comparator automatic recall, aggregated per independent site | New prospective decision rule. Lock one primary endpoint, superiority margin, safety criteria and multiplicity treatment before confirmation |

**Power check.** Even under independence, six nonzero paired differences allow only 64 sign assignments. The best possible exact one-sided p-value is 0.015625. The first Holm cutoffs are 0.00417 for H2 and 0.00833 for H3. At least nine and eight nonzero independent pairs respectively would make even one rejection mathematically possible. More pairs may be needed for useful power. Reusing benchmarks further limits interpretation.

The [illustrative V4 simulations](../../v4/reassessment/tables/illustrative_power.csv) highlight the difference. With 32 simulated independent sites, a standardized shift of 0.5, 10% zero changes and latent correlation 0.5, all tests passed in about 24% of H2 trials and 42% of H3 trials. These figures apply only to those assumptions. Re-run the [power model](../../v4/reassessment/feasibility.py) using the proposed primary outcome, realistic site variation, missing classes, effect margin and review constraints. Report both joint and individual decision probabilities. No fixed site count follows from the old simulation.

**Analysis checks.** Preserve negative, inconclusive and unavailable results. Average the three seeds within each historical direction, then give directions equal weight. Use exact signed ranks with tied midranks, drop zero differences and assign p = 1 when all are zero. Keep planned comparisons in their family. Report raw and adjusted p-values, paired effects in percentage points and interval scope. Within-benchmark uncertainty should resample feature groups jointly across compared methods. Independent-site uncertainty should resample or test sites according to the locked design.

### Regression and release checklist

- [ ] All 18 historical run identities, source holdouts and target digests pass. All 54 corrected masks match. Protected files and V3/V4 evidence retain their hashes.
- [ ] A test that swaps the two Boolean flags fails. Target and final-validation labels cannot enter tuning. Permuting target labels leaves fitted artifacts, scores and decision masks unchanged.
- [ ] A shifted feature order, wrong time unit, missing protocol, ambiguous join, duplicate key and group overlap each trigger a documented failure or exclusion.
- [ ] Threshold selection handles tied probabilities, exactly 5% source FPR, no feasible alerting cutoff, and zero class counts. Changing row order leaves original-ID rankings invariant.
- [ ] A constant V receives no claim of predictive value. Invalid rows are always referred in gated arms. Mandatory referrals over capacity produce an infeasible result.
- [ ] Every attack is counted once. Automatic recall never exceeds the same classifier's ungated recall. Under a fixed classifier and nested accepted sets, automatic true positives cannot decrease as coverage increases.
- [ ] Each comparison records its model, source, target, seed, population, denominators, protocol and status. Re-running a stage reproduces deterministic tables and masks. Record software versions and explain any numerical tolerance.
- [ ] Verify the 19 historical comparisons separately from the V5 candidate analysis. Update a versioned report, notebook, paper and slides together after verification. Preserve unrelated Gaps 4–8 and all historical verdicts.

### Proposed execution order

These commands specify the interface to build. No V5 runner or new model is included in this plan.

```powershell
python -B results/v5/run.py --stage inventory
python -B results/v5/run.py --stage calibration
python -B results/v5/run.py --stage classifiers --arms R0 R1
python -B results/v5/run.py --stage features
python -B results/v5/run.py --stage classifiers --arms R2 R3 R4
python -B results/v5/run.py --stage fusion
python -B results/v5/run.py --stage referral
python -B results/v5/run.py --stage cohorts
python -B results/v5/run.py --stage statistics --scope retrospective
python -B -m unittest discover -s results/v5/tests -v
python -B -m pytest -q -p no:cacheprovider
python -B results/v5/run.py --stage verify
```

**First milestone.** Deliver the calibration wrapper, its tests, replay parity and the paired R0/R1 threshold report. Use E3 and E4 as the first diagnostic comparison, then complete all six directions. If higher source recall fails to transfer, report that finding and proceed to R2–R4 without adjusting any cutoff against target labels. A successful implementation can still produce an unsupported hypothesis.
