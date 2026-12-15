# QACS-IDS · Reassessment of transfer, risk fusion and referral

**V4.1 · 15 December 2026 · Corrected retrospective analysis**

The original random forests lost 29.75 macro-F1 percentage points on average across benchmarks. At 80% automatic coverage the saved policy made fewer errors among automated decisions, while it automatically detected a smaller fraction of all attacks. The three registered claims remain unsupported at the 5% level. These results do not establish equivalence or rule out improvements.

[Endpoint register](tables/outcomes_v4.csv) · [Protocol](protocol.yaml) · [Input hashes](manifests/inputs.json) · [Verification](manifests/verification.json)

[Research paper (PDF)](publication/QACS_IDS_Paper_V4.pdf) · [Editable paper (Word)](publication/QACS_IDS_Paper_V4.docx) · [Review slides (PowerPoint)](publication/QACS_IDS_Review_V4.pptx) · [Slide handout (PDF)](publication/QACS_IDS_Review_V4.pdf)

| Question | Direct comparison | Result |
|---|---|---|
| H1 · Transfer | Each forest's cross-benchmark macro-F1 against its source holdout | Five of six directions declined. W = 1, two-sided p = 0.0625 |
| H2 · Fusion | Combined risk against U, D and V at four equal workloads | 0 of 12 met the criterion. Smallest Holm p = 0.9375 |
| H3 · Referral | Original QACS against the unrestricted forest at three coverage levels | 0 of 6 met the criterion. Smallest Holm p = 0.65625 |

## Transfer

[All 18 matched pairs](tables/h1_pairs.csv) share the same fitted forest and decision cutoff within a comparison. The source average was 61.69% and the target average was 31.94%. The mean change ranged from −36.75 to −20.44 percentage points when one direction was omitted. E3 increased by 5.23 points despite low attack recall.

![Changes in macro-F1](figures/transfer_effects.png)

V3 combined some controls by source and used a lower-tail test. [Replaying that procedure](tables/h1_v3_reproduction.csv) gives p = 0.03125. The [registered wording](../../../docs/hypotheses.yaml) asks whether performance differs. The [primary analysis](tables/h1_tests.csv) uses a two-sided test on six direction means, one primary H1 test and all 64 sign assignments. The [sensitivity analysis](tables/h1_sensitivity.csv) averages by source (three units, p = 0.25) and separately shows the exploratory 18-run result. The repeated target sets limit interpretation of the latter.

## Risk fusion

The [historical grid](tables/ablation_replay.csv) reproduces 1,728 rows under source thresholds, stable fixed-count ranking and target quantiles. The corrected [12 comparisons](tables/h2_primary_12.csv) use the same label-independent tie order for all methods within a run. The labels and group IDs are excluded from the key, which uses a digest of ordered features, row position, training seed and a fixed salt.

At 80% coverage, accepted error was 57.35% with fusion, 57.58% for uncertainty alone, 58.41% for domain distance and 58.32% for the rule score. At 50%, fusion was 0.88 points worse than distance. [All eligible target rows](tables/signal_diagnostics.csv) tied on V in every run. A3 measures the tie order alone. Hard-invalid inputs are excluded separately. Two [alternate orders](tables/h2_tie_contrasts.csv) gave 0.22–0.23 points of improvement over U at 80%.

![Error among accepted decisions](figures/risk_coverage.png)

[Source weights](tables/fusion_weights.csv), [full risk curves summarized by area](tables/aurc_replay.csv) and the [historical family of 28 tests](tables/h2_secondary.csv) are separate from the primary evidence. An [exploratory standardized U+D model](tables/ud_candidate.csv) selected regularization using three grouped folds of the source selection split. At 80%, its error was 57.31% versus 57.30% for group-weighted logistic fusion. [Calibration by predicted class](tables/class_calibration.csv) is descriptive.

## Referral and automatic detection

| Automatic coverage | Accepted error | Accepted FPR | Automatic detections / all attacks | Referred / all attacks | Missed / all attacks |
|---|---:|---:|---:|---:|---:|
| 100% RF | 58.32% | 9.71% | 12.21% | 0.00% | 87.79% |
| 90% | 57.43% | 9.72% | 10.84% | 13.15% | 76.02% |
| 80% | 56.77% | 9.83% | 9.72% | 24.29% | 65.99% |
| 70% | 56.00% | 9.95% | 8.51% | 35.25% | 56.23% |

These are equal-weight means. The [ungated RF](tables/h3_rf_baseline.csv) labels every row. Accepted error divides errors by all accepted rows. Accepted FPR divides automated false alerts by accepted benign rows. Automatic recall divides automated detections by all attacks, including referrals. At 80%, [accepted attack recall](tables/workload_summary.csv) was 12.50%. It excludes referred attacks. The fall in automatic recall was largest in E5, where referral removed 7.98 percentage points of automatic detections. The [attack accounting](tables/attack_dispositions.csv) counts an inspected flow as unresolved.

![Automatic detection, referral and missed attacks](figures/workload_and_missed_attacks.png)

**Calibration defect.** In [the historical ToN-IoT training script](../../v3/gap1/run_v3_gap1.py), the correctness and hard-invalid arguments were reversed relative to the [calibration signature](../../../src/defense/risk_fusion.py). The [12 affected saved policies](tables/calibration_audit.csv) put all weight on V. Every eligible row tied. Their fixed-count outcomes depend on tie order. The primary H3 analysis faithfully describes those saved policies. It cannot establish meaningful risk ranking for these twelve runs.

Recalibrating with named arguments on source selection alone gave [57.35% error, 11.91% accepted FPR and 11.40% automatic recall at 80%](tables/h3_policy_sensitivity.csv). [None of the six corrected sensitivity contrasts](tables/h3_recalibrated_sensitivity.csv) passed. H2 fits its own weights, and its tie key differs from the historical H3 key. The H1 classifier predictions are unaffected by referral weights.

[All 594 historical acceptance masks](tables/coverage_replay.csv) were verified against their saved masks. The [72 prior ranking tests](tables/h3_secondary.csv) and [equal-workload comparisons](tables/matched_workload.csv) remain secondary. The [separate E3 model study](tables/e3_candidate.csv) reproduced the original balanced histogram gradient boosting results. The historical candidate repeated the argument reversal. With the corrected weights and the RF tie convention, accepted recall at 80% ranged from 3.03% to 21.82%, with accepted FPR of 23.30%–38.69%. No operational acceptability threshold was specified.

## What can be inferred

The [inventory](tables/run_inventory.csv) contains 18 runs, 12 distinct forest file hashes, four ordered target digests and three benchmarks. Each direction reuses one cohort across seeds. E1/E6 share UNSW, E2/E4 share ToN-IoT and the CIC samples for E3/E5 partly overlap in feature space. The 23 recovered network CSV files contain 22,339,021 rows, of which 200,000 form the ToN-IoT sample. This verification covers the recovered subset. The original distribution remains incomplete. E1/E3 have sealed historical inputs. The remaining hashes document the current snapshot only.

[Source partition checks](tables/split_checks.csv) use the original exact feature groups. [H3 intervals](tables/h3_primary_6.csv) use 1,999 paired resamples of six-decimal feature groups within each target benchmark. Group weights are shared across all affected methods, seeds and directions. At 80%, the mean error reduction was 1.55 points with a conditional 95% interval of 0.79 to 2.32. This describes within-sample variation. Signed-rank tests compare directions. The descriptive direction bootstrap ranges in other tables reflect sensitivity to direction composition. Neither approach estimates variation between independent sites.

The primary tests use separate Holm families of 1, 12 and 6. With six nonzero differences, even the smallest one-sided exact p-value of 0.015625 exceeds both first H2 and H3 Holm cutoffs. The eight and nine independent pairs needed to make a first rejection mathematically possible for H3 and H2 respectively are lower bounds only. [Illustrative power simulations](tables/illustrative_power.csv) vary standardized effects and independent site counts, with 10% zeros and latent endpoint correlation 0.5. These scenarios supply no deployment requirements. Before collecting new data, define meaningful improvements, review capacity, acceptable recall loss and power. Reserve independent sites for confirmation. H4–H8 remain outside this reassessment.

## Reproduce

From the repository root with the original data, models and Python environment available, run the following commands. The cache stores derived predictions and can be recreated by the inventory stage.

```powershell
python -B results/v4/reassessment/run.py --stage inventory
python -B results/v4/reassessment/run.py --stage gap1
python -B results/v4/reassessment/run.py --stage gap2
python -B results/v4/reassessment/run.py --stage gap3
python -B -m unittest discover -s results/v4/reassessment/tests -v
python -B -m pytest -q -p no:cacheprovider
python -B results/v4/reassessment/run.py --stage verify
```

Each file under `masks/` records the ordered row IDs, target digest, six-decimal feature-group hashes and boolean decisions. A, B and C represent source-frozen, matched-count and target-quantile policies respectively. The original V3 evidence and project hypothesis table remain historical snapshots.

The [outcome table](tables/outcomes_v4.csv) expresses effects as fractions. Multiply by 100 to read percentage points. The H1 level of 100 specifies classification on all rows. For H2 and H3 the level is the requested percent of all rows to automate. Empty rate cells indicate undefined denominators, with the reason in the corresponding measurement table. The H3 secondary table preserves the earlier sign convention of candidate minus baseline in percentage points. It must be read separately from the primary reductions.
