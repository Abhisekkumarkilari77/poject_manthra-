# Cross-domain research gap review and implementation plan
## Decision register

The count of four addressed gaps uses a limited research definition. An investigation can be complete even if the proposed cure fails. All eight have experimental evidence. Two method claims are unsupported and two are partial. The new protocol experiment directly updates the evidence for Gaps 1 and 8. Other statuses refer to earlier evaluations.

| Gap | Status | Evidence and unresolved question |
|---|---|---|
| 1. Generalisation | Addressed as a benchmark study | Six directions measured. Reliable transfer remains open. |
| 2. Risk fusion | Unsupported | V8 RF8 AURC 0.639 versus RF0 0.596. Lower is better. |
| 3. Recall preservation | Unsupported | V8 P8 automatic recall 24.95% at nominal 80% rank coverage. Accepted FPR 30.76%. |
| 4. Robustness | Partial | Measurement tests completed. Archived original inspection benefit appeared only in E1 and E3. |
| 5. Explanation reliability | Partial | V8 cosine 0.833 with repeated neighbours and 0.516 with unique matches. Additivity is verified. |
| 6. Explanation efficiency | Addressed for cost | V6 saved 82.18% of SHAP calls while explaining 19.6% of errors. Repeat for any replacement model. |
| 7. Leakage prevention | Addressed within audited pipeline | Historical checks passed. Repeated benchmark use limits confirmation. Recheck every future split. |
| 8. Compatible features | Addressed for the restricted contract | F3, F6 and F11 established. Protocol now linked. Byte semantics and other optional measurements remain open. |

## Completed work and reproducing the comparison

Use the existing project Python environment from the repository root. The commands regenerate the new protocol tables, leaving the archived benchmarks intact. Local archives, V5 caches and V7 split bundles must remain available.

    python -B results/foundation/scripts/08_protocol.py
    python -B results/foundation/scripts/09_compare.py
    python -B results/foundation/scripts/10_evidence.py

1. The CIC audit used non-label fingerprints, multiplicity checks and agreement on 78 numeric fields within relative tolerance 1e-8. Both 200,000-row sample orders and primitive measurements were reproduced. Code 0 stays unknown. The cohorts can overlap.
2. Both UNSW members streamed to completion. ToN sampling used the historical order of 23 members, chunk size 250,000 and seed 42. All selected member contents matched prior SHA-256 records. The extra joins assert unique positions, exact duration and packet counts, and exact labels as an independent check after pairing. The raw ToN ZIP remains truncated. Use the verified processed archive. A successful UNSW member read does not certify full archive integrity.
3. Frozen V7 indices supply 20,000 training and 20,000 target rows per run. Use V8 source medians, signed logs, Extra Trees with 40 trees, balanced class weights, depth 12 and minimum leaf size 8. Fit logistic calibration on source calibration data. Maximise recall minus FPR on source selection rows under the 10% source FPR constraint.
4. Compare F3 against F4, F6 against F7 and F11 against F12. Each added field is one categorical measurement. Full encoding uses four indicators for TCP, UDP, ICMP and unknown. The sensitivity analysis uses TCP and UDP only. Keep every row. Inspect classification/slices.csv for per-category errors. Unknown includes observed tokens outside the small mapping, not just missing values.
5. Verify 54 controls against V8, 54 full encoding runs and 54 sensitivity runs. Average three seeds before direction-level paired tests. Report all three comparisons with Holm correction. The primary screen requires balanced accuracy and recall of at least 65%, FPR at most 20% and neither predicted class above 95%. These project targets are provisional.

## Next work in priority order

### 1. Diagnose classification before fitting another risk model

For each direction inspect classification/runs.csv. The diagnostic recall ceiling is the highest recall on the observed ROC at or below the specified FPR. It uses evaluation labels only for diagnosis. Never export an operating threshold from this diagnostic. It is an upper bound for a threshold change on these particular scores, not for future classifiers.

- Low ceiling means threshold adjustment alone cannot meet the target on that run. Prioritise better measurements and investigate conditional label mismatch.
- High ceiling but poor deployed recall suggests calibration or threshold transfer needs investigation. Compare source-selected operating points across independent source groups. Freeze the policy before any new target evaluation.
- E1 and E4 first require a predicted-class collapse audit. E2 and E3 require missed-attack analysis. E5 and E6 require false-alarm analysis. Record benign and attack denominators, missingness, protocol frequency and label-family composition for each slice. Retain native attack categories before harmonisation. Avoid pooling incomparable categories.
- Uncertainty in rare slices should be visible. Report event counts with confidence intervals. Undefined rates remain missing. Use flow groups for resampling where stable group IDs exist.

Deliver a direction-by-direction failure register, class-conditional distributions and threshold feasibility table. Do not promote a model solely for improving average balanced accuracy.

### 2. Repair data limitations and extend Gap 8

Obtain exporter definitions for forward and backward byte counters, packet aggregation, header inclusion, payload, retransmissions, zero-length records, direction and timeout conventions. Record the exact exporter version and supporting source for every assertion. ToN has separate byte and IP byte fields. Keep bytes and byte-derived features excluded until the layer can be matched.

Check directional timing in CIC and UNSW, service and state in UNSW and ToN, and volume definitions for each pair. Build separate pair contracts for E1/E3, E2/E5 and E4/E6. Freeze compatible fields before scoring. Compare on identical retained records and report exclusion rates by class. If there is no compatible new measurement, start a separate common-extractor study with authorised captures or independently verified standardised datasets. A replacement CIC benchmark changes the question. Derived copies of the same capture cannot count as independent sites.

Recover the truncated raw archive only from a trusted original source into a new file. Validate expected size, publisher checksum when available, member availability and selected-member identities. Preserve the original evidence. Full-archive recovery is unnecessary for repeating the current processed-network experiment.

### 3. Rebuild a credible classifier and repeat Gap 1

Predefine a small model panel of logistic regression, Extra Trees and gradient boosting. Compare confirmed independent measurements, a reduced representation and derived features. Use group-disjoint source training, calibration, selection and validation. Compare raw versus calibrated probabilities with Brier score, reliability plots and class-specific recall. Keep source-only transfer separate from pooled-source generalisation and unlabeled target adaptation. Exclude final target groups from adaptation.

Use the same seeds and row IDs for every paired comparison. Report mean, worst direction, per-seed variance, and how many runs meet every criterion jointly. Require all directions to pass before claiming universal transfer. Report a narrower claim if only some pass. Lock the candidate on source evidence. A new classifier selected after reviewing these targets needs fresh confirmation.

### 4. Gap 2 risk fusion

Freeze the classifier, thresholds, feature contract and row IDs. Persist probabilities, source out-of-fold errors and validity flags. Learn uncertainty, distance and error calibration from disjoint source groups. Compare every signal alone, pairs, equal weights, historical weights and regularised error prediction on the very same errors. Keep hard validity separate. Fix tie breaking and primary comparison before evaluation.

Use AURC as primary, with error AUROC, average precision, calibration, highest-risk fifth error capture and score collapse as secondary. Suggested milestone is 10% lower AURC versus a source-selected single-signal control and no collapse. If simpler scores win, retain them and report the fusion hypothesis as unsupported.

### 5. Gap 3 selective decisions

For each source model compare automatic prediction, uncertainty referral, best single-signal referral and the proposed policy. Test 5%, 10% and 15% accepted FPR limits with specified minimum coverage of 80% or 95%. Record infeasible source configurations explicitly. Evaluate source-frozen thresholds separately from rank-based coverage and report realised workload.

Count only accepted true positives in automatic recall, divided by all attacks. Report accepted and overall FPR with denominators. Record how many attacks were referred and how many remained undetected. With fixed class predictions referral alone cannot increase automatic recall over full prediction. Compare against matched referral baselines and separately test any change in classifier threshold. Reject operational claims when improved recall depends on excess false alarms or workload.

### 6. Gap 4 measurement reliability

Repeat the 12 existing defensive measurement conditions on each frozen replacement model. Pair each degraded row with its clean version. Track numerical failures, flags, class-specific consistency, recall loss, balanced accuracy loss and false-positive increases. Prespecify a five-point mild-noise non-inferiority margin and report upper confidence bounds alongside absolute clean performance. Keep the archived black-box result qualified. Stable wrong predictions do not establish robustness.

### 7. Gap 5 explanation validity

Use at least 500 prespecified target records per run where possible. Hold the explained class and output scale fixed. Check numerical additivity, repeated backgrounds, ranks, signed cosine and semantic attribution sums. Compare random, repeated, unique and distance-restricted matching on comparable distance bands. Report retained fraction, reused neighbours and unmatched rows. Check median-replacement fidelity and model-randomisation controls. Use top-one agreement for F3 because top-three overlap is automatic.

Validate reliability scores on held-out explanation failures. A high average score without predictive discrimination is insufficient. Report agreement for correct and incorrect decisions separately. Make any claim conditional on the matching protocol and representation.

### 8. Preserve Gaps 6 and 7 and confirm externally

Repeat full versus selective explanation timing on the same machine, including background construction. Record wall time, call count, memory, error coverage and class balance at equal budgets. Retain random audit sampling to measure missed errors. Recompute split digests, duplicate-group overlap, preprocessing-fit provenance and target-access logs. Require zero unexplained leakage violations.

Before collecting independent results, freeze hypothesis directions, margins, multiplicity families, seeds, missing-data handling and stop criteria. The six directions share three datasets. Additional seeds or rows improve precision but do not create independent sites. Report direction-level effects, source and target sensitivity and paired uncertainty. Obtain genuinely new sites or captures for external confirmation. Preserve all negative results and version every approved contract.
