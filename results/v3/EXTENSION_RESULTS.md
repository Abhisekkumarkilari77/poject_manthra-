# V3 six-direction evaluation of robustness and explanation stability

The [executed notebook](../../notebooks/QACS_IDS_Colab_and_Jupyter.ipynb) contains **Evaluation overview**, **Query-limited robustness** and **SHAP explanation reliability**. The [HTML export](../../notebooks/QACS_IDS_Colab_and_Jupyter.html) includes both figures. Earlier two-direction reports remain historical records.

## Findings

**H4 shows a direction-dependent inspection benefit.** Of 42 tests, 13 passed the 0.05 Holm threshold. Three concern budget differences, four concern method differences and six concern inspection. The six inspection results occurred in E1 and E3. None of the four additional directions showed a significant reduction in silent misses from inspection. A referral counts as a review, with no assumption about the eventual human decision.

**H5 shows lower explanation stability on the fixed observations in each direction.** The first estimate in each row weights distinct target flows equally. The second weights groups of identical rounded six-feature values equally. Positive values indicate lower cosine similarity than the 5% noise control.

| Transfer | Flows | Mean loss by flow (95% interval) | Groups | Mean loss by group (95% interval) |
|---|---:|---:|---:|---:|
| E1 · CIC to UNSW | 597 | 0.4233 (0.4034–0.4432) | 224 | 0.2947 (0.2722–0.3211) |
| E2 · CIC to ToN | 600 | 0.4796 (0.4558–0.5032) | 379 | 0.5158 (0.4822–0.5492) |
| E3 · UNSW to CIC | 598 | 0.4183 (0.3981–0.4400) | 435 | 0.4586 (0.4356–0.4830) |
| E4 · UNSW to ToN | 600 | 0.2438 (0.2285–0.2588) | 371 | 0.2437 (0.2229–0.2644) |
| E5 · ToN to CIC | 598 | 0.5176 (0.4926–0.5420) | 448 | 0.5018 (0.4714–0.5315) |
| E6 · ToN to UNSW | 598 | 0.3602 (0.3369–0.3842) | 228 | 0.3991 (0.3477–0.4494) |

The largest adjusted p-values were 2.12 × 10⁻⁹⁰ by flow and 1.62 × 10⁻³³ by feature group, rounded up. These estimates are conditional on the observed benchmark cohorts. The six directions reuse three datasets. New, independent network captures are still needed to assess transfer beyond those datasets. The V6 analysis uses a different noise control and inferential unit.

## Query-limited robustness

- The [preflight manifest](gap4_ext/manifests/preflight.json) binds the 12 additional 200-tree forests to their metadata, preprocessing, six ordered features and leakage audits. All 164 protected file hashes matched the reference before and after evaluation.
- The runner reused the 12 existing per-seed observation files for E2, E4, E5 and E6. It combined 28,800 fixed records with the 14,400 historical E1 and E3 records. It issued no new model queries for generating the archive. The [shared validation and additional checks](gap4_ext/phase2/integrity_audit_6dir.json) verified all 43,200 scored-input hashes, 18 model identities, exact configuration coverage, arithmetic identities, observation keys and query accounting.
- The [216 configurations](gap4_ext/phase3/attack_summary_6dir.csv) each contain 200 observations. [Transition and capture rates](gap4_ext/phase4/transition_and_capture_metrics_6dir.csv) average the three seed rates. Empty conditional denominators stay undefined. Unconditional rates include pre-existing misses.
- The [42 H4 contrasts](gap4_ext/phase5/h4_6dir_statistical_results.csv) average repeated seeds for each original target ID before paired tests. Friedman tests compare four budgets for each method and three methods at the largest budget. One-sided Wilcoxon tests compare the ungated forest with the inspection policy at that budget. No within-flow variation receives p = 1. Holm correction covers all 42 contrasts together.

![Miss rates by budget](gap4_ext/figures/attack_vs_budget_6dir.png)

## SHAP explanation reliability

The [V3 pairing protocol](gap5/H5_PROTOCOL.md) supplies the noise model, background, reference matching and repeated-measure reduction. Each run has 200 source identity pairs, 200 noise pairs, 200 nearest-source pairs and 2,400 archived comparisons. The [72 cells](gap5_ext/phase3/shap_reliability_6dir.csv) combine 36,000 newly evaluated pairs and 18,000 historical pairs. The original 50-background draft checkpoints were excluded.

The [paired analysis](gap5_ext/phase4/h5_6dir_statistical_results.csv) tests the primary cosine endpoint in each direction. It averages the 12 repeated observations within each flow and seed, then gives each available seed equal weight per original ID. Each unit has its own six-test Holm family of two-sided signed-rank tests. The historical E1 and E3 p-values are adjusted again in these new families. Pointwise bootstrap intervals use 5,000 resamples. Secondary stability and fidelity metrics remain descriptive.

**Numerical limitation.** Each new run instantiates RFShap with a verified 200-row training background. The optimized implementation groups identical scaled inputs and processes background rows in sets of 64 while preserving their weights. It evaluated 23,413 distinct scaled vectors across the 12 runs. On 96 sampled vectors the maximum absolute attribution difference from native RFShap was 2.99 × 10⁻⁸ or less. The largest error in the additivity check across all unique inputs was below 3 × 10⁻⁸ for the rounded SHAP trees.

The installed SHAP 0.51.0 interventional implementation stores split thresholds as single-precision values. Its rounded-tree probability differed from the original forest by as much as **0.3497** on a scaled input in E4, seed 22. The [lineage table](gap5_ext/manifests/pair_lineage.csv) records maxima per new run. This limits interpretation of explanation fidelity near split boundaries. Detector decisions and reported robustness outcomes retain the original model outputs.

![Explanation stability and paired loss](gap5_ext/figures/shap_reliability_6dir.png)

## Reproduction

Run these commands from the repository root with the original byte-preserved benchmark inputs. The accelerated backend uses Numba. Notebook execution uses nbclient, nbconvert, nbformat and a Python 3 kernel. The robustness runner reads the merged archive when the local partial files are absent. The SHAP analysis reuses only checkpoints with matching input, code, lineage and pair-file checksums. The optional `--native` flag evaluates every unique vector through the installed RFShap implementation and replaces the local extension checkpoints.

```powershell
python -B results/v3/gap4/run_v3_gap4_ext.py
python -B results/v3/update_extension_notebook.py 12
python -B results/v3/gap5/run_v3_gap5_ext.py --threads 4
python -B results/v3/update_extension_notebook.py 13
python -B results/v3/update_extension_notebook.py 8
foreach ($gap in 1,3,4,5) {
    python -B -m unittest discover -s "results/v3/gap$gap/tests" -v
}
python -B -m pytest -q -p no:cacheprovider
```

The overview command exports the HTML after the requested cells have executed. The other notebook sections retain their saved outputs. The preflight lock uses file bytes, so line-ending conversion of historical inputs can invalidate a checkout. Investigate any mismatch before using the measurements.
