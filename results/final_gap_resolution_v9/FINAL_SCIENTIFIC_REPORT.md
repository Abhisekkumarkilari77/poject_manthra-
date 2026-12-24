# QACS-IDS v9 scientific review

**No gap is verified as fully filled at the requested scope.** The registered CSV tests and the uniform PCAP work have different populations. E1–E6 uniform evaluation remains blocked. See FINAL_GAP_COMPLETION_MATRIX.csv for the scope of each finding.

## Dataset evidence

All five CIC hashes matched. Of 2,221,016 flows, the replay reproduced 2,086,291 stored feature rows and labels exactly, including 320,702 attacks and 1,765,589 benign examples. The bidirectional daily annotation rule excluded 129,688 conflicting flows and 5,037 unmatched flows. Only 646,375 matched tuples were one-to-one. Agreement with the original rule does not establish per-event correctness.

Observed timestamp differences clustered around 3 and 15 hours, consistent with an ambiguous 12-hour clock. The review retained the calendar date, subtracted three hours from capture time, folded the hour modulo 12, and required unique tuple-minute matches with duration differences at most 1 ms. This produced 1,765 review candidates. None were admitted to training. On Wednesday, excluded flows had median 14 packets versus 6 for retained flows. Friday medians were 14 versus 4. This is evidence of selection differences. Timeout effects were not separately identified.

The 8 recovered UNSW captures yielded 315,244 flows. Each passed member length, CRC, SHA-256 reread and packet boundary checks. These establish local integrity only. Matching required TCP or UDP, a unique bidirectional tuple with exact start and end seconds in the released labelled flow files, and consistency with exact event records. Of 115,958 candidate labels, 4,705 were attacks. The remaining 199,286 flows were excluded. The fragments include adjacent capture boundaries and cannot be assumed independent.

## Reproducibility and scope

Seeds 11, 22 and 42 were used. CIC development drew up to 18,000 rows per day with sampling seed 42, removed connection and predictor signatures previously seen on earlier days, trained on Monday through Wednesday, calibrated on Thursday and evaluated on historical Friday. The risk ablation uses a fixed 0.5 operating point separate from the source-optimized classifier threshold.

The proposed CSV replay checked 18 runs and 144 risk rows. The foundation cache reproduced 162/162 AURCs with the seeded random tie ordering in its original evaluation code. Using stable sorting instead changed AURC by up to 0.006738. The two conventions are recorded in prediction_replay.csv.

## Source model experiments

Tuesday and Wednesday alternated as held source days. Training used Monday and the remaining day. This is a separability diagnostic that uses the held source labels to bound the best feasible threshold. It does not select an operating point for deployment. Counts out of six source-day and seed combinations were denoising_ae 5, experts 3, trees 1, balanced_mlp 0, benign_coral 0, contrastive 0, group_dro 0, mahalanobis 0. The denoising autoencoder reached its iteration limit before convergence. The contrastive and benign covariance-alignment models showed poor transfer. No model was promoted on these diagnostics.

## Recovered UNSW temporal study

Four captures supported classifier fitting and two expanding-window error folds. Capture 13 calibrated probabilities, 14 fixed policies, and 15 and 16 supplied 15,193 development rows. We removed 120 seconds at both ends of each capture and excluded connections and exact predictor signatures seen in earlier captures. Adjacent traces on one date share a network environment. These estimates apply only to retained rows and do not count toward E1–E6.

Both source caps selected the same cutoff for each seed. Across 6 distinct capture and seed results, 6 met the numerical classifier criteria. Balanced accuracy ranged from 98.45% to 99.33%, recall from 98.80% to 100.00%, and FPR from 1.35% to 2.07%. Testing with the default 0.5 classifier gave mean AURC 0.000250 for entropy, 0.000272 for ranking and 0.000291 for GroupDRO. The distance signal used 3 and 15 neighbors and the consistency signal used protocol-specific benign PCA. Conditional error heads are separate extensions.

Mondrian singleton selection and conditional Pareto selection met coverage, FPR and zero recall loss together in 0/24 development checks. No conformal guarantee is asserted under drift. The paired clock trial had an upper capture-resampling bound of 0.24% across metrics and thresholds. The two-capture resampling distribution has only four ordered draws. It cannot establish robust confidence bounds.

TreeSHAP diagnostics sampled 250 rows per held capture per seed. The maximum additivity RMSE was 3.68e-13. The largest mean cosine after label randomization was 0.221. The source-calibrated trigger explained 1404/1500 sampled rows. Maximum absolute attribution discrepancy for those selected was 0. Mean time savings of 2.12% missed 10%. This single-run comparison excludes trigger construction and includes batch deduplication in the selective timing. Deletion uses the training mean at the three highest absolute attribution coordinates. Only 6, 9, 12 predictions were incorrect in the respective samples. Runs with fewer than 20 observations in either correctness group were marked undefined. These diagnostics are separate from the original SHAP cohort.

## Test evidence

The current suite returned 257 passed, 11 skipped, 5 warnings in 35.12s. The historical suites returned 5 failed, 75 passed, 3 warnings in 24.51s / 1 failed in 9.79s / 1 failed in 8.74s. The seven archived failures cover missing Holm values, historical inventory and digest drift, and unavailable V7 and V8 notebook paths. The original locks and p-values were preserved. See TEST_REPORT.json and pytest.log.

Independent replay using the notebook exports from Git revision 872aede passed for releases 7, 8 in scratch copies. V8 exports matched the archived checksums. The original release paths in the workspace remain absent. The historical Holm sensitivity table checked 7 missing test values against their matched rows. All outcomes within each matched row were tied. For this sensitivity analysis only, those comparisons use the degenerate null convention of a zero statistic and p equal to one. Holm adjustment was recomputed across 42 comparisons. This leaves the archived table unchanged.

## Why the gaps remain open

1. The CSV transfer checks failed. In CIC development, Thursday calibration retained only ten attacks after filtering. The calibrated baseline had zero Friday recall for seed 22. Class-balanced ExtraTrees with three directional ratios produced Friday balanced accuracies between 97.58% and 99.01%. The same held-out day was already studied, and removal of overlapping signatures changes the population.
2. The historical CIC aggregate gain was 2.78%. Fusion lost against the best signal on each separate day. Nested source group splits compared three single signals with pairwise logistic ranking on frozen classifier errors. The ranking trial reduced mean fusion AURC from 0.6117 to 0.5981. The matched single-signal control still achieved 0.5420. The separate adaptive fallback is logged in row_audit.csv. The base classifier was frozen before these folds.
3. An oracle can reject at most the coverage budget. Even spending the entire budget on false positives leaves 4 of 36 CSV cases infeasible. These need classifier changes. The new CIC uncertainty thresholds met the source constraints in 4/6 cases. Infeasible source policies were withheld.
4. The original small-noise CSV gate passed. Track B E5 seed 42 separately lost 6.82 percentage points of recall. The new CIC diagnostic perturbed within-flow time measurements together by up to 1%. Its maximum recall loss was 0.00%. A single Friday capture cannot support capture-level uncertainty estimates.
5. The signed fidelity difference is small or negative in most original runs. The separate valid-adversarial table reports 9,000 pairs with 5 unidentifiable separations. Pair counts alone cannot prove uniqueness. The replayed mixed cohort has 500 distinct row IDs per run. Its errors and deletion probabilities were checked against frozen labels and predictions. The observed base-value dispersion in shap_replay.csv is a consistency check. It does not independently recover the expected value.
6. Historical savings average 73.36% for CIC and 56.10% for Track B. The latter was recalculated from times. CIC values were averaged from recorded percentages. In the new Friday checks the trigger ran on 62 of 1500 rows. Selected and full TreeSHAP agreed on those rows. The omitted rows have no measured fidelity guarantee. Each timing is a single warmed run and memory covers Python allocations only. Interventional sensitivity used 32 examples per seed with backgrounds of 16 and 64. The small incorrect cohorts of [5, 15, 6] cannot support a reliable new separation claim.
7. Historical flags reported zero failures. Of 18 replays, 12 lack target cohort hashes. There are 4 distinct ordered target group sequences. Shared group values occur in 18 selection–target comparisons. Identical feature groups alone cannot establish reuse of an individual flow. Confirmation requires independent captures.
8. NFStream 6.6.0 was used for both available families. Only 35 of 37 extracted columns are predictive. The partial UNSW coverage and missing ToN-IoT PCAPs prevent full semantic validation.

## Statistical validation

The registered evaluator used the strongest single signal within each run. Lower AURC is better. Direction-clustered intervals are based on six directions. Repeated targets limit independence. Three seeds on Friday do not supply three separate capture groups.

| CSV analysis | Mean paired gain | 95% lower bound |
|---|---:|---:|
| Remaining-gaps tables | -14.12% | -26.86% |
| Frozen proposed replay | -26.10% | -48.11% |
| Pairwise ranking trial | -23.25% | -45.01% |

For the ranking trial, one-sided sign flips over all 64 direction sign assignments gave p values 0.9844 and 1.0000 at zero and 10% gain. Holm correction within this two-test family gave 1.0000 and 1.0000. These exploratory tests assume symmetric independent direction effects. They do not adjust for earlier architecture searches.

The historical selective replay had accepted-recall gain lower bounds of -0.0143 and -0.0143 at the 80% and 95% gates. Both miss zero. Observed coverage was checked separately because the registered function groups by nominal coverage.

The original signed SHAP separation passed in 5/18 runs. Only 2 lower bounds reached 0.05 in the additional 1,000-resample feature-group bootstrap. This interval is descriptive. The historical data do not supply independent capture identifiers for this cohort.

## Remaining blockers

The [UNSW-NB15 source page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) identifies the PCAP collection and event files. The local archive ends inside 17.pcap, 19,134,708 payload bytes short. The eight verified captures can be retained. Individual original missing captures with verified provenance would suffice. A full replacement is optional. The roughly 100 GB collection exceeds available space.

The [ToN-IoT source page](https://research.unsw.edu.au/projects/toniot-datasets) describes raw network PCAPs and SecurityEvents_GroundTruth_datasets. The local TON-IOT.zip ends inside a Linux process log. Its verified prefix includes no PCAP. The processed network ZIP passes CRC checks and contains CSV files. Both university URLs redirected to a page returning HTTP 503 during local retrieval. No verified alternative supplied individual captures within the authorized download limits. No large files were downloaded.

A complete three-family extraction, verified time alignment, independent cohorts and full E1–E6 regressions remain outstanding. This execution covers a subset of the proposed architectures. It does not implement the full requested JCRS-V2 suite, all adaptation methods, complete specialist verification, or deployment caching. The inventory records files and selected hashes. It is not a manual review or independent reconstruction of every historical checkpoint and notebook.
