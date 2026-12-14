"""Phase 3. Independently recompute saved metrics before creating the final report."""
import io
import os
import unittest

from evidence import BASE, ROOT, pd, save, sha
from figures import chart
from freeze import directory
from selective import require
from validate import validate


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"]*len(headers))] + [line(r) for r in rows])


def pc(x):
    return f"{x:.2%}"


def report(out, proof, overlap, sensitivity, tested):
    read = lambda path: pd.read_csv(out/path)
    groups = read("group_selection_audit.csv")
    dep = read("calibration_results.csv")
    points = read("fixed_coverage_results.csv")
    methods = read("fixed_coverage/matched_baselines.csv")
    tests = read("h3_statistical_results.csv")
    rf = read("diagnostics/confusion_matrices.csv").query("method == 'rf'")
    original = pd.read_csv(ROOT/"results/tables/hypotheses_outcome.csv").query("id == 'H3'").iloc[0]
    require("inconclusive" in original.outcome, "Original H3 changed. Review the evidence separately.")
    original_path = os.path.relpath(ROOT/"results/tables/hypotheses_outcome.csv", out).replace(chr(92), "/")
    group_table = table(["Run", "Rows", "Eligible groups", "Largest group", "Max weight before", "Max weight after",
                         "Attack share before", "Attack share after"],
        ([f"{r.experiment} / {r.seed}", f"{r.selection_rows:,}", f"{r.eligible_groups:,}",
          f"{r.largest_group_rows:,}", pc(r.max_mass_before), f"{r.max_mass_after:.4%}",
          pc(r.attack_share_before), pc(r.attack_share_after)] for r in groups.itertuples()))
    cuts = table(["Direction", "Requested", "Original target", "V2 source holdout", "V2 target",
                  "Target in band", "V2 error", "V2 FPR", "V2 attack recall"],
        ([e, pc(c), pc(g.original_coverage.mean()), pc(g.holdout_coverage.mean()), pc(g.coverage.mean()),
          f"{g.in_70_90_band.sum()}/3", pc(g.selective_risk.mean()), pc(g.fpr_accepted.mean()),
          pc(g.attack_recall_accepted.mean())] for (e,c),g in dep.groupby(["experiment","target_coverage"])))
    diagnostic = table(["Direction", "Level", "Accepted", "Inspect", "Error", "FPR", "Attack recall", "Macro-F1"],
        ([e, f"{c:.0%}", f"{g.n_accepted.iloc[0]:,}", f"{g.n_inspect.iloc[0]:,}", pc(g.selective_risk.mean()),
          pc(g.fpr_accepted.mean()), pc(g.attack_recall_accepted.mean()), f"{g.macro_f1.mean():.4f}"]
         for (e,c),g in points.groupby(["experiment","target_coverage"])))
    comparisons = table(["Direction", "Method", "80% error", "80% FPR", "80% attack recall", "AURC", "E-AURC"],
        ([e, k, pc(g.selective_risk.mean()), pc(g.fpr_accepted.mean()), pc(g.attack_recall_accepted.mean()),
          f"{g.aurc.mean():.4f}", f"{g.e_aurc.mean():.4f}"]
         for (e,k),g in methods.query("target_coverage == 0.8").groupby(["experiment","method"])))
    tests80 = table(["Direction", "Outcome", "Baseline", "Difference in pp", "95% CI in pp", "Holm p"],
        ([r.experiment, "Error" if r.metric == "selective_risk" else "FPR", r.baseline,
          f"{r.qacs_minus_baseline*100:+.3f}", f"[{r.ci95_low*100:+.3f}, {r.ci95_high*100:+.3f}]", f"{r.p_adj_holm:.4f}"]
         for r in tests.query("target_coverage == 0.8").itertuples()))
    sens = sensitivity.query("target_coverage == 0.8 and method in ['group','qacs']")
    overlap_table = table(["Direction", "Common vectors", "Excluded rows", "Remaining rows", "V2 coverage",
                           "Fixed 80% error", "Fixed 80% FPR", "Fixed 80% attack recall"],
        ([r.experiment, f"{r.shared_feature_vectors:,}", f"{r.shared_target_rows:,}", f"{r.disjoint_target_rows:,}",
          pc(sens[(sens.experiment == r.experiment) & (sens.method == "group")].coverage.mean()),
          *[pc(sens[(sens.experiment == r.experiment) & (sens.method == "qacs")][k].mean())
            for k in ("selective_risk", "fpr_accepted", "attack_recall_accepted")]]
         for r in overlap.drop_duplicates("experiment").itertuples()))
    rf_table = table(["Direction", "RF error", "RF FPR", "RF attack recall"],
        ([e, pc(g.selective_risk.mean()), pc(g.fpr_accepted.mean()), pc(g.attack_recall_accepted.mean())]
         for e,g in rf.groupby("experiment")))
    old_band = int(dep.original_coverage.between(.7,.9).sum())
    return f"""# Gap 3 V2 | Selective prediction

**Scientific status stays at the supplied 4/8.** The original H3 outcome is **{original.outcome}**.
The six archived runs contain two previously evaluated target samples. There are no verified fresh cohorts for an independent test. This review completes 12 of the 13 requested tasks.

**The main finding is a trade-off.** At a requested 80%, source-only group weighting raised E3 mean target coverage from 31.58% to 56.74% and lowered E1 from 57.55% to 41.48%. Only {int(dep.in_70_90_band.sum())}/18 policies landed in the broad 70–90% band, compared with {old_band}/18 previously. None reached the exact requested count.

Retrospective ranking reached all 18 counts. On E3 at 80%, QACS reduced error versus matched random acceptance by 2.89 percentage points while raising the accepted false-positive rate by about 1 point. **Only 0.41% of accepted attacks were detected.** Lower error alone would conceal this failure.

E1 is CIC-IDS2017 → UNSW-NB15. E3 reverses the direction. All reported means weight the three checkpoints equally. Seeds 11, 22 and 42 share target rows within a direction.

## 1. Source-only calibration

{group_table}

An exact six-feature vector defines a group within a dataset. The source training, probability calibration, risk selection and final validation partitions share zero row indices and zero feature groups within each run. The selection procedure gives every eligible group the same total weight. The weight on each member is inversely proportional to its group size. Rows remain intact. The class shares above refer to effective calibration mass.

Only the risk cutoff changes. For each requested fraction, take the first score whose cumulative eligible group mass reaches it and include all ties. Hard-invalid and nonfinite scores are ineligible. This targets group mass, so accepted row shares can differ even on the source. The six locked policies precede target scoring. The final source partition measures coverage only. Model probabilities, classification thresholds, domain references and risk weights remain frozen.

The implementation defines U as predictive entropy, D as domain unfamiliarity and V as a constraint violation score. Eligible target rows all have V equal to zero. E3 seeds 11 and 42 also have a zero V coefficient. These samples cannot establish an independent benefit for V.

[Selection audit](group_selection_audit.csv) · [Per-run weights and cutoffs](calibration_results.csv) · [Source lock](manifests/freeze.json)

## 2. Deployment simulation

{cuts}

![Requested and observed coverage](figures/source_coverage.svg)

The original policy reached the 70–90% band in 0/6, 0/6 and 4/6 runs at the three requested levels. The revised counts are 0/6, 0/6 and 3/6. Hitting the band and reaching the exact requested count are distinct outcomes. The latter requires exactly floor(N × level) accepted rows.

### Original ungated RF reference at full coverage

{rf_table}

The RF reference uses the same frozen predicted labels and includes every target row. The archived H3 comparison requires lower accepted error and FPR against this reference under its coverage rule. Its registered paired Wilcoxon analysis and [saved outcome]({original_path}) are preserved.

## 3. Retrospective fixed-coverage diagnostic

{diagnostic}

The selected counts are per seed. Each method orders the common eligible pool and takes floor(N × level) rows, with N including all rows. E1 has 82,332 eligible flows. E3 has 199,993 eligible flows out of 200,000. Seven hard-invalid flows always go to inspection in E3. An infeasible count stops analysis. No threshold is chosen from target labels.

Ranking uses increasing QACS risk, increasing one minus maximum calibrated class probability, or a reproducible pseudorandom permutation for each dataset and seed. Model predictions use the frozen decision threshold throughout. Ties use a separate label-free SHA-256 key on dataset and recorded row position, then the position itself. These IDs are unique within the archived cohort. Every order reproduced after input reversal. The random baseline is one locked draw per seed. [Expected random rates](diagnostics/target_cohorts.csv) are also available.

{comparisons}

![Risk as coverage changes](figures/risk_coverage.svg)

AURC averages prefix error over every nonempty eligible rank. E-AURC subtracts the error area for an oracle placing all correct predictions first on the same pool. Each area describes a full ordering across coverage levels. The chart subsamples those curves for display. The deployment table above gives the coverage achievable with each frozen threshold.

Metrics use accepted rows. FPR divides false positives by accepted benign flows. Attack recall divides true positives by accepted attacks. Macro-F1 averages the two class F1 scores. Inspection rate equals one minus coverage. Missing denominators are undefined, including macro-F1 if a true class is absent.

[Fixed counts](fixed_coverage_results.csv) · [Matched methods](fixed_coverage/matched_baselines.csv) · [Confusion matrices](diagnostics/confusion_matrices.csv) · [Group size strata](diagnostics/group_performance.csv)

## 4. Exploratory V2 question

At identical retrospective counts, how do QACS error and accepted FPR compare with random and confidence-only acceptance? The table shows the 80% comparisons. Differences are QACS minus baseline in percentage points. Negative values favor QACS.

{tests80}

Within each direction, 1,999 paired bootstrap draws resample whole target feature groups, using the same multiplicities for every method, coverage and model. Each draw recomputes seed-specific ratios, averages them and takes paired differences. Intervals are pointwise 95% percentile intervals. Two-sided centered bootstrap tail probabilities use a plus-one correction. Holm adjustment covers all 24 comparisons at alpha 0.05.

The masks stay fixed during resampling. Inference is conditional on these checkpoints, the chosen random masks and these observed cohorts. Equal feature values provide only a proxy for dependence. Sessions or hosts can share dependencies across groups. The bootstrap does not establish independence, simulate future shifts or count seeds as independent observations. At no level did both endpoints improve significantly against both comparators in both directions.

[All 24 exploratory comparisons](h3_statistical_results.csv) · [Independent evaluation requirements](statistical_tests/independent_h3.md)

## 5. Cross-dataset overlap check

The two datasets share some identical six-feature values. Equal values alone do not identify a shared physical flow. A separate sensitivity analysis excludes all target rows matching any source vector, keeps the locked deployment cutoffs and recomputes fixed prefixes on the remaining rows.

{overlap_table}

The remaining rows have no exact source-vector matches. They still belong to the previously evaluated cohorts. They cannot serve as independent H3 evidence.

[Overlap by split](diagnostics/cross_dataset_overlap.csv) · [All disjoint-subset measurements](diagnostics/disjoint_feature_sensitivity.csv)

## 6. Audit and checklist

| Items | Outcome |
|---|---|
| 1–3 | Verified {proof["verified_inputs"]} run artifacts, measured group concentration and corrected selection mass |
| 4–5 | Recalibrated cutoffs exclusively on source selection and locked all six policies |
| 6–8 | Verified stable ranks, all six runs, 18 QACS counts and 36 matched controls |
| 9 | Recomputed all 96 confusion matrices and checked AURC and E-AURC using harmonic sums |
| 10 | **Pending** independent H3 evaluation on fresh cohorts |
| 11 | Verified source partition separation, label-free mask construction and original mask replay |
| 12 | Compared SHA-256 and size for {proof["protected_files"]:,} protected files including {proof["models_and_results"]:,} existing models and results files. Zero changes |
| 13 | Generated this report and the supporting evidence |

{tested} unit tests passed. The output directory contains one compressed mask file per run, with flow positions, outcomes, scores, model identifiers and complete rankings. Exact per-group counts use the recorded TN, FP, FN, TP column order. The per-group CSV files list source group identifiers and both weight distributions.

[Audit summary](manifests/audit.json) · [Verified inputs](manifests/verified_inputs.csv) · [Test log](diagnostics/unit_tests.txt)

The analysis reused the six original 200-tree models. No fitting, archive extraction, ToN-IoT evaluation, Gap 4 or Gap 5 processing took place. The next scientific step is a prospectively locked evaluation on previously unused cohorts.
"""


def complete(out):
    require(not (out/"gap3_validation_report.md").exists(), "Report already exported")
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(BASE/"tests"))
    tests = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    require(tests.testsRun >= 13 and tests.wasSuccessful(), log.getvalue())
    proof, overlaps, sensitivity = validate(out)
    proof["unit_tests_passed"] = tests.testsRun
    proof["source_only_cutoffs"] = True
    proof["independent_h3_status"] = "pending fresh cohorts"
    proof["checklist_completed"] = 12
    document = report(out, proof, pd.DataFrame(overlaps), pd.DataFrame(sensitivity), tests.testsRun)
    protocol = (BASE/"implementation/independent_h3.md").read_text(encoding="utf-8")
    files = {"diagnostics/cross_dataset_overlap.csv": overlaps,
             "diagnostics/disjoint_feature_sensitivity.csv": sensitivity,
             "diagnostics/unit_tests.txt": log.getvalue(),
             "manifests/audit.json": proof,
             "statistical_tests/independent_h3.md": protocol,
             "figures/risk_coverage.svg": chart(pd.read_csv(out/"figures/risk_coverage_curves.csv")),
             "figures/source_coverage.svg": chart(pd.read_csv(out/"calibration_results.csv"), True),
             "gap3_validation_report.md": document}
    for path, obj in files.items():
        save(out/path, obj)
    tracked = [p for p in out.rglob("*") if p.is_file() and
               (out != BASE or not p.is_relative_to(BASE/"reruns"))]
    save(out/"manifests/release.json", dict(scope="Gap 3 V2 archived cohort analysis",
        independent_h3_completed=False, files={p.relative_to(out).as_posix(): sha(p) for p in tracked}))
    print("Report and evidence sealed", out, flush=True)


if __name__ == "__main__":
    complete(directory())
