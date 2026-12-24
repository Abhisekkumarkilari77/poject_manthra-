# Implementation plan for Gaps 3, 4 and 5

**Scope** — E1 (CIC-IDS2017 → UNSW-NB15) and E3 (UNSW-NB15 → CIC-IDS2017), seeds 11, 22 and 42. This plan uses the 14 December 2026 release. All proposed modules, commands and outputs below are future work unless described as existing.

## 1. What to do first

Begin with the Gap 3 coverage report and the shared evidence checks. They can run against the six existing 200-tree models without retraining. Prepare the Gap 4 evidence importer and Gap 5 paired analysis in parallel. Both depend on independent, authorized benchmark records for their final scientific results.

| Gap | Evidence available now | Remaining question | First deliverable |
|---|---|---|---|
| 3 · Selective prediction | 54 selective rows with saved masks. All six model replays passed. | Do accepted error and accepted false-positive rate both fall at an achieved coverage between 70% and 90%? | A per-run coverage and eligibility report, followed by a separate fixed-coverage analysis |
| 4 · Robustness | No current 200-tree robustness release. An audit found 14,385 inconsistent records in the archived 14,400-row export. | Does the supplied evaluation show systematic differences, and does inspection capture invalid or borderline cases? | A read-only importer, validation report and comparison of recorded outcomes |
| 5 · SHAP reliability | 18 measured condition/run combinations, 36,000 matched pairs, six explicitly unmeasured conditions | Do explanations change for the same observations under the missing condition? | A matched clean-reference table, pair audit and paired inference |

**Decision rule for the paper.** Record evidence completeness separately from hypothesis support. A valid negative result can answer a research question. An absent condition, a missing denominator or an underpowered comparison stays inconclusive. A new exploratory analysis cannot retrospectively change an earlier hypothesis.

## 2. Preserve the current experiment

1. Run the existing `python scripts/check_cohorts.py` from the repository root. Compare its six run IDs and manifest digests with [cohort_verification.csv](../results/tables/cohort_verification.csv). Investigate any mismatch before a new analysis. The command refreshes that verification CSV.
2. Keep the current archives, model bundles, masks, predictions and manifests unchanged. Store new work under a versioned directory such as `results/runs/gap_followup/<analysis_id>/`. Use a separate staging directory for prospective shared tables. A failed validation must leave the current release usable.
3. Write a protocol addendum in a new file such as `docs/gaps_3_4_5_protocol_v2.md`. Preserve [the original hypotheses](hypotheses.yaml). Record the primary endpoints, comparison populations, pairing keys, independence assumptions, treatment of ties, exclusions, minimum counts, correction family and missing-data decisions before computing new outcomes.
4. Bind every analysis to its parent run ID, canonical manifest digest, model SHA-256, feature mapping hash, target cohort hash, seed, direction and real-data flag. Include the evaluation code digest and the analysis configuration. Reject mismatches, duplicate keys and silent mixing with the [historical inventory](../results/_archive_100tree/inventory.csv).
5. Store original records read-only, with input checksums and a provenance statement. Keep failed rows and a reason code in a separate audit report. Do not rewrite an observed record to make it pass a validation check.
6. Test the staged version twice. Repeated analysis of the same frozen inputs should reproduce masks, IDs, counts and deterministic metrics. Keep environment and timing metadata separate from deterministic comparisons.

### Statistical limits shared by the three gaps

The six rows per comparison represent two transfer directions and three model seeds per direction. The seeds reuse target observations. They measure model variability and cannot establish independence across populations. Report each direction separately, pair identical observations, and present the existing pooled seed-level tests as exploratory. Repeated model seeds, repeated budgets or thousands of per-flow rows do not create thousands of independent experiments.

For new confirmatory work, specify the intended population and independent sampling unit before collecting data. Use independently held-out sites, capture periods or other defensible groups if their provenance permits. Estimate the required number of groups from a predeclared meaningful effect, expected variance and multiplicity adjustment. If group identifiers or fresh cohorts are unavailable, scope results to these exact samples and state that limitation.

The current helper refuses Wilcoxon tests with fewer than five finite pairs. That is an implementation floor, not a power calculation. With six independent, nonzero, untied pairs, the smallest possible two-sided exact signed-rank p-value is 2/64 = 0.03125. Holm adjustment across two or more such tests can make significance impossible at 0.05. Do not relax the correction, pool correlated rows or change the direction of the test after seeing results.

## 3. Gap 3 — selective prediction

### 3.1 Reproduce the shortfall

The following percentages are measured target coverage for `qacs_three_signal` from [selective_results.csv](../results/tables/selective_results.csv). The column headers are source calibration requests.

| Run | 70% request | 80% request | 90% request |
|---|---:|---:|---:|
| E1 · 11 | 44.84% | 50.38% | 72.17% |
| E1 · 22 | 41.28% | 56.58% | 86.94% |
| E1 · 42 | 43.32% | 65.69% | 77.86% |
| E3 · 11 | 8.94% | 8.94% | 48.58% |
| E3 · 22 | 46.60% | 69.08% | 71.34% |
| E3 · 42 | 16.63% | 16.73% | 65.33% |
| Runs inside the 70–90% band | 0/6 | 0/6 | 4/6 |

The [current contrast table](../results/tables/hypothesis_contrasts.csv) therefore has zero, zero and four eligible pairs. H3 remains inconclusive. At the 80% request, there were zero hard-invalid rows per E1 run and seven per E3 run. Those counts cannot explain the coverage shortfall. Investigate how the source risk distribution, target risk distribution and tied scores differ.

**Implementation**

- Add `scripts/analyze_coverage.py`. Read the frozen predictions, risk thresholds, selection scores and `acceptance_masks.npz` through [replay.py](../src/evaluation/replay.py). Reconstruct selection scores with frozen components if needed. Record achieved source coverage, target coverage, invalid count, nonfinite risk count, boundary-tie count and the number of rows below, at and above the selected threshold.
- Produce `coverage_diagnostics.csv` with 18 rows for the three requested operating points. Add source and target empirical risk distribution plots with the original threshold marked. Retain the reason each comparison is excluded.
- Keep [selective_gate.py](../src/defense/selective_gate.py) and the original deployment policy unchanged during this audit. Check that the frozen A7 mask, three-signal 80% mask and deployed mask agree exactly. Other methods and other cutoffs can have different coverage. All methods using the same predictions must agree on all-row FPR.

### 3.2 Separate two scientific questions

**A. Does the original source-only policy transfer?** Keep the original masks and report coverage feasibility as a result in its own right. The existing 80% request missed the target band on six of six runs. The original conditional comparison of accepted errors remains unresolved. To obtain new confirmatory evidence, freeze a policy using only source training, calibration and selection data, then evaluate once on fresh, independently chosen target cohorts. Keep the source final validation partition out of policy design. Record every out-of-band cohort. If the policy repeatedly misses the coverage requirement, report that failure explicitly.

**B. Does risk ranking help when an analyst can review a fixed fraction of a batch?** Add a separate, exploratory batch analysis. This uses the distribution of unlabeled target scores and changes the deployment assumption. It is a useful analysis of the existing data but cannot establish source-only performance. If project rules exclude target-dependent ranking even for an offline analysis, retain only A.

1. In a new `src/evaluation/fixed_coverage.py`, implement a mask builder that accepts a row ID, risk score, hard-invalid flag, predeclared fraction and tie key. It must never receive labels, attack categories, prediction correctness or outcome aggregates.
2. Use 80% as the proposed primary batch point. Report 70% and 90% as secondary points. With N total rows, take floor(0.8 × N) at 80%. At the inclusive band boundaries, round the lower endpoint up and upper endpoint down. Rank only finite, eligible rows by increasing risk. Always send hard-invalid and nonfinite rows to inspection. Report infeasibility if eligible rows are fewer than the quota.
3. Break equal-risk ties using a deterministic digest of the frozen cohort ID, sample ID and a predeclared salt. Keep the same tie order across coverage points. Log the boundary score, tie count and selected count. Do not pick the ordering with the best observed performance.
4. Freeze the masks and their hashes before joining labels. Join by cohort and row ID with one-to-one validation. Use the same RF labels and decision thresholds. Compare with the preregistered full-coverage RF baseline. Include same-coverage uncertainty-only and deterministic random selection as separate diagnostic comparators.
5. Save accepted count, inspected count, coverage, accepted errors, accepted benign count, accepted false positives, accepted attack count, accepted recall, all-row FPR and accepted FPR. Undefined denominators produce a missing value and a reason code. Report differences in percentage points, paired uncertainty intervals and the number of independent units.
6. In [hypothesis_checks.py](../src/evaluation/hypothesis_checks.py) and [make_tables.py](../scripts/make_tables.py), keep the original H3 and the proposed batch analysis in distinct rows. Mark the latter exploratory. A favorable H3 requires improvement in both accepted error and accepted FPR under the declared rule. Report a valid negative result when estimable comparisons fail the rule.

**Acceptance tests for the proposed 80% batch analysis.** These expected counts come from a label-free feasibility check on the saved risk columns. They are not new performance results.

| Run | Eligible rows | Accepted quota | Rows tied at cutoff | Needed from tie |
|---|---:|---:|---:|---:|
| E1 · 11 | 82,332 | 65,865 | 3,105 | 2,065 |
| E1 · 22 | 82,332 | 65,865 | 3,105 | 1,732 |
| E1 · 42 | 82,332 | 65,865 | 2,850 | 1,634 |
| E3 · 11 | 199,993 | 160,000 | 467 | 248 |
| E3 · 22 | 199,993 | 160,000 | 1 | 1 |
| E3 · 42 | 199,993 | 160,000 | 12 | 9 |

Add `tests/test_fixed_coverage.py` covering label permutation, input row reordering with stable IDs, ties, all-invalid inputs, insufficient capacity, zero benign acceptances, nonfinite risk and nested 70/80/90% masks. Ensure the original H3 result stays unchanged after building the exploratory table.

**Completion evidence** — coverage diagnostics, immutable masks, per-run metrics and a reproducible comparison with explicit coverage and uncertainty. The new batch question can be answered independently. The original H3 requires adequate eligible evidence under the original source-only rule.

## 4. Gap 4 — independent robustness evidence and defensive auditing

The dependency is an authorized, independently supplied evaluation package tied to the current model and cohorts. This plan covers evidence intake, data-quality controls and statistical analysis. It excludes building or running evasion routines. Without the package, deliver the validator and record the scientific result as unavailable.

### 4.1 Specify the incoming record contract

| Record | Minimum contents |
|---|---|
| Evaluation manifest | Provider, authorization or provenance reference, collection date, protocol version, parent run and model identities, file checksums and exclusions |
| Per-observation evidence | Original sample ID, unique observation ID, parent cohort, recorded condition and budget, valid/invalid/borderline status, observed outcomes, inspection decision and accounting fields |
| Scoring provenance | Immutable reference to the exact scored input, its digest and matching clean reference. Preserve the original record independently of any display format. |
| Configuration summary | Unique configuration key, eligible and excluded counts, observed denominators, measured rates, missingness and uncertainty |
| Gap 5 linkage | Stable identifiers for each usable clean/comparison pair and the associated frozen explainer configuration |

The existing contract expects six parent runs, 12 recorded configurations per run and 200 distinct observations per configuration. That gives 72 configuration rows and 14,400 observation records. The same original flow can recur across configurations. Count it once per configuration and account for repeated observations during inference.

### 4.2 Validate before analyzing

1. Add a read-only `scripts/validate_robustness_package.py` and reusable checks in [evidence_validator.py](../src/evaluation/evidence_validator.py). Store a machine-readable audit report with expected, observed, missing, duplicate and rejected counts per cohort.
2. Require an exact match to the declared configuration grid and the six current parent runs. Check all identifiers and SHA-256 digests, validate row membership and reject stale 100-tree records, synthetic records, duplicate IDs and incompatible feature mappings.
3. Check recorded arithmetic identities, units, finite values and accounting totals against the immutable scored records. Compare the raw values with the displayed export. An export can be internally consistent while differing from the model input. The [current reporting helper](../src/evaluation/cohort_evidence.py) alone cannot prove scoring provenance.
4. Recalculate each summary from the accepted raw observations. Verify the declared eligibility rules, true denominators, recorded limits, inspection counts and consistency with stored summaries. A missing denominator remains undefined. Preserve and explain exclusions. Any unresolved mismatch blocks publication of the affected comparison.
5. Verify that compared observations share the same original IDs across paired conditions. Equal row counts alone are insufficient. Keep observations with missing pairing information out of paired inference and report the affected counts.

### 4.3 Assess H4 honestly

- Define the primary rate, eligible population, validity categories and inspection endpoint in the addendum. Separate existing classifier errors from changes in outcome. State how repeated measurements of a single flow are grouped.
- Review [the existing H4 code](../src/evaluation/hypothesis_checks.py). It calculates within-type Friedman tests across recorded budget levels. These tests alone do not establish between-type differences or the effect of validity constraints. Plan separate prespecified comparisons for those claims and use a correction across the declared family.
- Use the same matched blocks across conditions. If independent blocks are scarce, report descriptive paired differences and uncertainty with explicit limits. Avoid treating the 14,400 records as independent trials.
- Report invalid and borderline inspection capture separately, with numerators and denominators. If the provider recorded no invalid or borderline cases, the corresponding capture claim is untested. A missing stratum cannot produce 100% capture.
- Publish the required release views only after validation. Keep the original package and validation report beside the derived tables. Preserve the missing-evidence failure in `check_outputs.py` until real, complete evidence exists.

**Tests** — add `tests/test_robustness_import.py` with non-operational tabular fixtures covering a missing configuration, repeated rows, wrong parent hash, swapped IDs, contradictory counts, raw/export disagreement, empty strata, zero denominator and mismatched summary rates. Include a test showing that an internally corrected export cannot override a mismatched raw record.

**Completion evidence** — a verified package covering all 72 configurations, traceable records, zero unresolved integrity discrepancies, reproduced summaries, and estimable comparisons for every claimed endpoint. Distinguish incomplete capture evidence from a valid negative result.

## 5. Gap 5 — paired SHAP reliability

### 5.1 Protect existing measurements

The current [SHAP registry](../results/tables/shap_reliability.csv) contains 24 status rows. Only 18 contain measurements. Each measured row has 2,000 pairs. [Six rows](../results/tables/shap_missing_conditions.csv) remain flagged `not_run`. Preserve the current three conditions, their 36,000 contributing pairs and the existing Gap 6 timing evidence.

### 5.2 Fix the comparison design before adding observations

In [run_pair.py](../scripts/run_pair.py), the clean-source stability reference compares each explanation with itself. The saved clean cosine and overlap average 1.0. That is a useful repeatability check. The current [H5 function](../src/evaluation/hypothesis_checks.py) contrasts this source baseline with the missing condition. A difference could reflect domain or cohort differences as well as the condition itself.

1. Add a separate analysis table for **matched clean target references**. For every supplied comparison record, resolve its original target observation from the same parent run using the cohort digest and sample ID. Carry both original and comparison input digests. A clean record from another dataset is ineligible.
2. Verify the complete model, preprocessor, feature order, explainer settings and actual 200-row source background digest. Reject any difference within a pair. Record explainer and library versions, top-k setting and matched reference ID.
3. Require at least 100 usable matched pairs for each of the six missing condition/run combinations, at least 600 usable pair records in total. Also count distinct original flows. Repeated measurements from the same flow must be grouped or reduced under a predeclared rule. The existing 100-pair minimum is a completeness check, not a guarantee of statistical power.
4. Extend [replay_explanations.py](../scripts/replay_explanations.py) with an offline input path for the validated package. Preserve the existing source-only background. Calculate both sides with the same frozen explainer, retaining per-pair metrics, an exclusion code, and digests for the input and attribution arrays. Reuse a clean attribution only after all identities match.
5. Keep self-comparison as a sanity check. For stability, report matched clean-to-comparison cosine similarity, rank correlation and top-k overlap. If testing additional change beyond ordinary noise, obtain a matched benign-noise reference on the same observations under a separate declared protocol. Never treat the existing unrelated clean-source rows as a matched target baseline.
6. Compute deletion fidelity for each side using identical reference values and random choices. For consistency, define the neighbor population once, exclude the observation itself and record the neighbor rule. Keep consistency undefined where fewer than two usable observations remain. Explicitly define the robustness endpoint or narrow the claim. The current five columns do not automatically establish four independent dimensions.
7. Declare the primary reliability endpoint, how degradation is signed, and the family of secondary tests. Apply the paired Wilcoxon procedure from H5 at the declared independent unit with Holm correction where applicable. Report effects, intervals, raw and adjusted p-values, zero differences, missing values and independent sample counts. Preserve the original source-versus-condition comparison as a separate descriptive result if available.
8. Update [cohort_evidence.py](../src/evaluation/cohort_evidence.py), [evidence_validator.py](../src/evaluation/evidence_validator.py) and the table builder. Derive condition status from actual usable pairs. An entry with zero usable pairs must never be counted as measured. Check that existing measured rows and parent digests remain unchanged.

**Tests** — add `tests/test_paired_shap_evidence.py` covering a wrong clean target ID, repeated original IDs, mixed backgrounds, wrong feature order, model mismatch, nonfinite attributions, 99 versus 100 usable pairs, self-reference, missing conditions, all-zero differences and a known paired difference. Test that rearranging input row order preserves ID-aligned results.

**Completion evidence** — 24 genuinely measured condition/run combinations, no missing conditions, no mixed identities within a run, valid matched references for all six new measurements and a reproducible statistical analysis. Report a negative outcome if the data do not support the degradation claim.

## 6. Delivery order and review gates

| Milestone | Work | Exit criterion |
|---|---|---|
| 1 · Baseline | Freeze the protocol addendum and six run identities | Current replay and all parent digest checks pass |
| 2 · Gap 3 diagnostics | Reproduce the coverage table and document exclusions | Eligible counts match 0, 0 and 4 at the three settings |
| 3 · Gap 3 follow-up | Implement fixed-coverage diagnostics and plan a fresh source-only assessment | Deterministic masks, correct denominators, separate original and exploratory outcomes |
| 4 · Gap 4 intake | Implement the evidence contract and negative tests | Invalid packages fail closed. Real analysis waits for independently supplied records. |
| 5 · Gap 5 pairing | Prepare clean-reference linkage and unit tests | Pair identities, backgrounds and counts are verified before scoring |
| 6 · Independent evidence review | Analyze the supplied package and run paired comparisons | Gap 4 summaries reproduce. Gap 5 has six additional measured conditions. |
| 7 · Release | Rebuild tables, run tests, inspect the notebook and update the gap matrix | Every claimed measurement is backed by a verified record and explicit outcome |

### Final verification

Run these existing commands in an isolated copy of the staged release. The first two refresh reports. Preserve the current release until the new evidence has passed review.

```powershell
python scripts/check_cohorts.py
python scripts/make_tables.py
python -m pytest -q -rs
python scripts/check_outputs.py
```

- Compare the six parent manifest digests before and after publication. Verify that unrelated Gap 6 timings and Gap 7 audits still reproduce.
- Inspect [hypothesis outcomes](../results/tables/hypotheses_outcome.csv), [contrasts](../results/tables/hypothesis_contrasts.csv) and [the gap matrix](gap_matrix.csv). Confirm that the original and follow-up analyses are clearly distinguished.
- Update both READMEs and the [research notebook](../notebooks/QACS_IDS_Colab_and_Jupyter.ipynb) using verified counts. Run the reporting cells from a clean kernel.
- Report skips by reason. Until fresh evidence arrives for Gaps 4 and 5, the strict release gate is expected to fail. A passing test suite alone cannot establish scientific closure.
