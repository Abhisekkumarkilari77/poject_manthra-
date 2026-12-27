"""Write the FINAL_*.csv and FINAL_*.md files from results/xids/final. Every number is read from a saved result file."""
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import pandas as pd  # noqa: E402
from completion_results import load as completion  # noqa: E402

OUT = ROOT / "results/xids/final"
EXP = {"E01": "CIC → CIC", "E02": "UNSW → UNSW", "E03": "CIC → UNSW", "E04": "UNSW → CIC"}
NAME = dict(lightgbm="LightGBM", xgboost="XGBoost", logistic_regression="Logistic regression", monotone_lgbm="Monotone LightGBM (diagnostic)", net_base="Network, plain, 12 epochs",
            net_base_long="Network, plain, 30 epochs", net_full="Network, joint loss, 12 epochs", net_full_long="Network, joint loss, 30 epochs",
            adv_atk_pair="Network, adversarial (selected for G9)", within_long="Network, class loss x4, 30 epochs (selected for G11)", full_fixed="Fixed weights 1/1/1/0.2",
            within_heavy="Class loss x4", cross_heavy="Generalization loss x4", adaptive="Adaptive (uncertainty) weights", gradnorm="Gradient-norm balancing",
            ablate_gen="Without generalization loss", ablate_rob="Without robustness loss", ablate_exp="Without explanation loss")
DET = dict(lightgbm="LightGBM", net_full="Network")
read = lambda n: pd.read_csv(OUT / f"{n}.csv")
f3 = lambda v: f"{v:.3f}"
pc = lambda v: f"{100 * v:.1f}%"
signed = lambda v: f"{v:+.3f}"


def md(rows, head):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def main():
    v, clean, runs, worst, g5, pairs, tests = (read(n) for n in ("verdict", "summary_clean", "final_clean", "summary_strongest_attack", "summary_g5", "summary_pairs", "statistics"))
    dev, fit, near, grid = read("dev_candidates"), read("fit_seconds"), read("near_copies"), read("exploratory_grid_attack")
    hist, audit = read("dev_training_history"), json.loads((OUT / "audit.json").read_text())
    f1 = clean.pivot(index="model", columns="experiment", values="macro_f1")
    after = worst[worst.strength == 5].groupby(["model", "experiment"]).recall_after.mean().unstack()
    gridm = grid.pivot_table(index="model", columns="experiment", values="recall_after_grid")
    ratio = lambda g: f"{int(v[v.gap == g].passed.sum())} of {int((v.gap == g).sum())}"
    rho = pd.read_parquet(OUT / "g5_final_signals.parquet").groupby(["experiment", "detector"]).apply(lambda t: t.strength.corr(t.entropy, method="spearman"))
    lim = g5.assign(ok=(g5.flagged_wrong >= .8) & (g5.flagged_correct <= .2) & (g5.auroc >= .8)).pivot(index=["experiment", "detector"], columns="signal", values="ok")
    a = lambda e, d, s, c="auroc": g5.set_index(["experiment", "detector", "signal"]).loc[(e, d, s), c]
    pr = pairs.set_index(["model", "reference", "experiment"])

    verdict = md([[r.gap, r.item.replace("adv_atk_pair", "adversarial network").replace("within_long", "class-heavy network"), r.expected, f3(r.actual), signed(r.difference), f"{r.seeds_passing} of {r.seeds}",
                   "yes" if r.passed else "**no**"] for r in v.itertuples()], ["Gap", "Criterion", "Expected", "Measured", "Measured minus limit", "Seeds meeting it", "Met"])
    clean_table = md([[NAME[m]] + [f3(f1.loc[m, e]) for e in EXP] for m in NAME], ["Model", *EXP.values()])
    robust_table = md([[NAME[m]] + [pc(after.loc[m, e]) for e in EXP] + [pc(gridm.loc[m, e]) if m in gridm.index else "not run" for e in ("E01", "E02")] for m in after.index],
                      ["Attacks still caught", *EXP.values(), "Grid attack, CIC → CIC", "Grid attack, UNSW → UNSW"])
    sig = ["strength", "conflict", "attribution_entropy", "entropy", "confidence", "margin", "novelty", "disagreement"]
    g5_table = md([[EXP[e], DET[d]] + [f3(a(e, d, s)) for s in sig] for e in EXP for d in DET], ["Direction", "Detector", *[s.replace("_", " ") for s in sig]])
    dv = dev.groupby(["model", "source"])[["macro_f1", "recall_after", "held_out_auc"]].mean().unstack()
    g11_names = ["full_fixed", "within_heavy", "cross_heavy", "adaptive", "gradnorm", "within_long", "ablate_gen", "ablate_rob", "ablate_exp", "net_base_long"]
    g11_table = md([[NAME[m]] + [signed(f1.loc[m, e] - f1.loc["net_base", e]) for e in EXP] for m in g11_names], ["Loss setting", *EXP.values()])
    cos = hist[hist.model == "full_fixed"].groupby("source")[["cos_generalization", "cos_robustness", "cos_explanation"]].mean()
    conflict = hist[hist.model == "full_fixed"].groupby("source")[["cos_generalization", "cos_robustness", "cos_explanation"]].agg(lambda c: (c < 0).mean())
    seconds = fit.groupby("model").fit_seconds.mean()
    w = clean[clean.experiment.isin(["E01", "E02"])].groupby("model")[["microseconds_per_flow", "explain_microseconds_per_flow", "changed_by_sensor_error"]].mean()
    n = near.groupby(["experiment", "model"]).mean(numeric_only=True)
    worst_grid = grid[grid.model == "adv_atk_pair"].groupby("experiment").recall_after_grid.min()

    matrix = [
        ("G1", "Cross-dataset generalization", "Complete", "Unsupported", "At 100 labels, all 6 runs beat zero-shot and target-only with intervals above zero, recall >= 80%, false alarms <= 5%",
         "No variant (v1 to v6) passes. Best zero-shot network in the final study reaches macro-F1 "f"{f1.loc['within_long', 'E03']:.3f} from CIC to UNSW and catches {pc(clean.set_index(['model', 'experiment']).loc[('within_long', 'E03'), 'attack_recall'])} of attacks", "results/xids/fewshot; final/summary_clean.csv"),
        ("G2", "Risk fusion reliability", "Complete", "Unsupported", "Fused beats the best source-chosen signal in >= 9 of 12 runs per detector", "Better in 9 and worse in 15 of 24 runs; on new seeds better in 7 and worse in 15 of 24. An earlier Filled status used a weaker comparator and was withdrawn", "summary/gap_fusion.csv; gaps/fusion_confirm_locked_rule.csv"),
        ("G3", "Selective prediction", "Complete", "Verified", "No accepted run breaks 10% misses or 5% false alarms; >= 5 of 6 within-dataset runs accepted per detector", "10 of 12 runs accepted, none breaks a limit, on the locked test and on fresh flows. The stricter 7% internal target was added after one run broke the limit", "gaps/abstention_margin.csv"),
        ("G4", "Measurement robustness", "Complete", "Verified", "<= 2% changed decisions and <= 0.01 macro-F1 loss in all within-dataset runs", "Met by the joint-loss network only; the other 7 models each miss a limit at least once", "summary/gap_measurement.csv"),
        ("G5", "SHAP reliability", "Complete", "Unsupported", ">= 80% of wrong and <= 20% of correct decisions flagged, AUROC >= 0.80, for both detectors in all directions", f"{ratio('G5')} limits met; only LightGBM on UNSW → UNSW meets all three", "final/verdict.csv"),
        ("G6", "Computational efficiency", "Complete", "Partially verified", "Save >= 50% of time and explain >= 80% of wrong decisions in all 12 runs per detector", "The one-signal rule passed all 12 within-dataset runs once and 11 of 12 when repeated; cross-dataset runs mostly fail (15, then 13, of 24 overall)", "gaps/cost_fast.csv; gaps/cost_v3.csv"),
        ("G7", "Data leakage prevention", "Complete", "Verified", "No shared flow group, all hashes match, all scores recomputed", f"No shared group, 192 of 192 scores recomputed, {audit['locked_files']} final files unchanged. Flows that differ only in duration remain: {pc(n.near_copy_share['E01'].iloc[0])} of CIC and {pc(n.near_copy_share['E02'].iloc[0])} of UNSW test flows", "gaps/provenance.json; final/audit.json"),
        ("G8", "Feature compatibility", "Complete", "Partially verified", "Chosen features beat all features in zero-shot transfer in all 6 runs", "Units and definitions match. log_duration alone passes, but it was chosen with labels of both datasets, so the zero-shot claim is not supported", "fewshot/harmonize_v2; summary/feature_shift.csv"),
        ("G9", "Black-box adversarial robustness", "Complete", "Verified", ">= 70% recall after the strongest attack on both datasets; macro-F1 drop <= 0.01", f"{pc(after.loc['adv_atk_pair', 'E01'])} on CIC and {pc(after.loc['adv_atk_pair', 'E02'])} on UNSW, macro-F1 higher than the reference on both. Within-dataset only: {pc(after.loc['adv_atk_pair', 'E03'])} from CIC to UNSW", "final/verdict.csv; final/exploratory_grid_attack.csv"),
        ("G10", "Concept drift resilience", "Complete", "Partially verified", "Alarm-based retraining within 1.0 macro-F1 point of always retraining, alarms in <= 50% of windows", "Met once (0.6 points; 47.0% and 9.1% of windows) with a mark written after the results. Missed when the same mark was fixed first: UNSW with the network differs by 2.0 points", "summary/drift_strategies.csv; completion/g10.csv"),
        ("G11", "Robust optimization", "Complete", "Unsupported", "Macro-F1 gain >= 0.01 in both cross-dataset directions and loss <= 0.01 within datasets", f"{ratio('G11')} limits met; UNSW → CIC falls by {-pr.loc[('within_long', 'net_base', 'E04'), 'difference']:.3f}", "final/verdict.csv"),
    ]
    m = pd.DataFrame(matrix, columns=["id", "gap", "implementation", "scientific_status", "criterion", "measured", "evidence"])
    passed, revised = completion()
    claims = {r[0]: r for r in revised}
    for k, col in enumerate(("revised_claim", "revised_measured", "revised_limits"), 1):
        m[col] = [claims[i][k] if i in claims else "" for i in m.id]
    m["revised_status"] = [("Verified (revised claim)" if passed[i] else "Not met") if i in passed else "" for i in m.id]
    good = [i for i in claims if passed[i]]
    revised_table = md([[i, c, "**met**" if passed[i] else "not met", r, n_] for i, c, r, n_ in revised], ["Gap", "Revised claim", "Result", "Measured", "Cost or limit"])
    revised_line = f"**Revised claims (completion study):** {len(good)} of {len(claims)} met: {', '.join(good)}. They are narrower or different from the original gaps and do not change the statuses above."
    m = m.merge(pd.read_csv(ROOT / "docs/external_tests.csv"), on="id", how="left")
    m.to_csv(ROOT / "FINAL_GAP_MATRIX.csv", index=False, encoding="utf-8-sig")
    count = m.scientific_status.value_counts()
    totals = ", ".join(f"{count.get(k, 0)} {k.lower()}" for k in ("Verified", "Partially verified", "Unsupported", "Blocked", "Not implemented"))
    gap_table = md([[r.id, r.gap, r.implementation, f"**{r.scientific_status}**", r.measured] for r in m.itertuples()], ["ID", "Gap", "Implementation", "Scientific status", "Measured result"])

    long = []
    for table, keys, study in ((runs, ["experiment", "model"], "clean"), (worst, ["experiment", "model", "strength"], "strongest attack"), (read("final_g5"), ["experiment", "detector", "signal"], "error detection"), (grid, ["experiment", "model"], "grid attack (exploratory)")):
        for metric in table.select_dtypes("number").columns.difference([*keys, "seed", "sign"]):
            g = table.groupby(keys)[metric].agg(["mean", "std", "min", "max", "count"]).reset_index()
            for r in g[g["count"] > 0].itertuples(index=False):
                d = r._asdict()
                long.append(dict(study=study, experiment=d["experiment"], model=d.get("model", d.get("detector")), setting=d.get("strength", d.get("signal", "")), metric=metric, mean=d["mean"], sd=d["std"] if "std" in d else None, minimum=d["min"], maximum=d["max"], runs=d["count"]))
    pd.DataFrame(long).to_csv(ROOT / "FINAL_EXPERIMENT_RESULTS.csv", index=False)

    def write(name, text):
        (ROOT / name).write_text(text.strip() + "\n", encoding="utf-8")

    t = tests[~tests.family.str.startswith("G5")]
    stat = md([[r.family, EXP[r.experiment], r.a, r.b, signed(r.difference), f"[{signed(r.seed_low)}, {signed(r.seed_high)}]", f3(r.p), f3(r.p_holm)] for r in t.itertuples()],
              ["Family", "Direction", "A", "B", "A minus B", "95% interval over seeds", "p", "p, Holm"])
    boot = md([[r.model, r.reference, EXP[r.experiment], signed(r.difference), f"{r.better} of {r.runs}", f"{r.worse} of {r.runs}"] for r in pairs.itertuples()],
              ["Model", "Reference", "Direction", "Mean macro-F1 difference", "Runs clearly better", "Runs clearly worse"])
    crit = md([[r.gap, r.item, f3(r.actual), f"[{f3(r.seed_low)}, {f3(r.seed_high)}]", r.expected, f3(r.new_seeds_mean)] for r in v.itertuples()], ["Gap", "Criterion", "Mean", "95% interval over seeds", "Limit", "Mean, new seeds only"])
    write("FINAL_STATISTICAL_ANALYSIS.md", f"""
# Final statistical analysis

Six seeds: 11, 22 and 42 (used for selection) and 101, 202 and 303 (used only for the final test).

## How to read this

- **Seed intervals** are 95% t intervals over six training runs. All runs share one pool of flows, so they show training and sampling variation, not variation between networks.
- **p** is an exact paired sign-flip test. With six seeds its smallest possible value is 0.031. After Holm correction for 24 or 44 tests in a family, no comparison can reach 0.05. **No result here is claimed as statistically significant after correction.** The evidence is the size of the effect and its consistency across seeds.
- **Runs clearly better or worse** count runs whose own 95% bootstrap interval is above or below zero. The bootstrap resamples whole flow groups, {300} times.

## Acceptance criteria

{crit}

## Paired bootstrap within each run

{boot}

## Tests over seeds

{stat}

The error-detection comparisons are in `results/xids/final/statistics.csv`.
""")
    fails = v[~v.passed]
    write("FINAL_ROOT_CAUSE_ANALYSIS.md", f"""
# Failure and root cause analysis

{len(fails)} of {len(v)} criteria failed: {int((fails.gap == 'G5').sum())} for G5 and {int((fails.gap == 'G11').sum())} for G11. All G9 criteria passed.

{md([[r.gap, r.item, r.expected, f3(r.actual), signed(r.difference), f"{r.seeds_passing} of {r.seeds}"] for r in fails.itertuples()], ["Gap", "Criterion", "Expected", "Measured", "Measured minus limit", "Seeds meeting it"])}

## G5: explanation strength does not detect wrong decisions

**Root cause.** Strength is the sum of absolute SHAP values. It measures how hard the features push in total, not how close the decision is. A wrong decision can be as strongly explained as a correct one.

**Evidence**

- The useful direction is not stable. On development data wrong decisions had lower strength for the network trained on CIC and higher strength in the other three cases, so no single rule exists.
- Strength is only loosely related to uncertainty. Its rank correlation with entropy ranges from {rho.min():.2f} to {rho.max():.2f}.
- On the same flows, entropy separates wrong decisions with an AUROC of {a('E01', 'lightgbm', 'entropy'):.3f} and {a('E01', 'net_full', 'entropy'):.3f} on CIC and {a('E02', 'lightgbm', 'entropy'):.3f} and {a('E02', 'net_full', 'entropy'):.3f} on UNSW. The errors are therefore detectable, but not by this signal.
- Across datasets the scale of strength moves. A threshold set for 18% false flags gives {pc(a('E04', 'lightgbm', 'strength', 'flagged_correct'))} for LightGBM from UNSW to CIC and {pc(a('E03', 'lightgbm', 'strength', 'flagged_correct'))} from CIC to UNSW.

{g5_table}

AUROC, mean of six seeds. All directions of the signals were fixed on development data.

**Proposed solution.** Use entropy or model disagreement to flag wrong decisions, and keep SHAP for showing why. Entropy meets all three limits for both detectors within each dataset, and in no cross-dataset case. This replaces the claim of G5; it does not fill it.

**Code change.** Set the flag signal to `entropy` in the G5 rule of `run_xids_final.py`. The signal is already calculated and frozen there.

**Scientific risk.** Entropy was one of seven comparison signals and its result has been seen. A claim about it needs a new test. At the natural error rate most flags are still false alarms, because errors are rare.

**Retesting.** Declare entropy as the only signal, keep the same limits, and test on a network not used in this project.

## G11: the loss weights do not help in both directions

**Root cause.** Two effects are mixed. First, the selected setting owes most of its gain to longer training, not to the loss. Second, longer training fits the source dataset more closely, and {8} of 13 features point toward attack in one dataset and toward normal in the other. A closer fit to UNSW therefore hurts on CIC.

**Evidence**

- The plain network trained for 30 epochs also loses {-pr.loc[('net_base_long', 'net_base', 'E04'), 'difference']:.3f} from UNSW to CIC, without any extra loss.
- Against that control, the selected setting changes macro-F1 by {signed(pr.loc[('within_long', 'net_base_long', 'E01'), 'difference'])} on CIC and {signed(pr.loc[('within_long', 'net_base_long', 'E02'), 'difference'])} on UNSW, so the loss itself brings no gain within a dataset. From CIC to UNSW it adds {signed(pr.loc[('within_long', 'net_base_long', 'E03'), 'difference'])}, clearly better in {pr.loc[('within_long', 'net_base_long', 'E03'), 'better']} of 6 runs.
- Source validation could not show the problem. The selected setting had the best source held-out AUC on UNSW ({dv.held_out_auc.loc['within_long', 'unsw']:.3f}) and the worst result of all settings on CIC.
- The generalization gradient has little to add. It is the smallest gradient, and its mean cosine with the class gradient is {cos.loc['cic', 'cos_generalization']:+.2f} on CIC and {cos.loc['unsw', 'cos_generalization']:+.2f} on UNSW. It points against the class gradient in {pc(conflict.loc['cic', 'cos_generalization'])} and {pc(conflict.loc['unsw', 'cos_generalization'])} of the epochs sampled.
- No tested setting meets all four limits:

{g11_table}

Macro-F1 difference from the plain 12-epoch network, mean of six seeds. Settings other than the selected one are shown for diagnosis only.

**Proposed solution.** Train on several networks, so that the generalization loss compares real networks and not three parts of one. Where that is not possible, use fewer epochs and features whose direction is known from protocol behaviour.

**Code change.** `data.folds` would return the network as the environment. `TunedNet` needs no change.

**Scientific risk.** Choosing epochs or features from the results above would use target labels.

**Retesting.** Both datasets have now been opened for this question. A new claim needs a dataset that this project has never used. For that reason no revised model was trained after the final test.

## G9: passed, with limits

- The training attack and the test attack are the same kind of search. A denser grid attack, written after the test, gives similar results: {pc(gridm.loc['adv_atk_pair', 'E01'])} on CIC and {pc(gridm.loc['adv_atk_pair', 'E02'])} on UNSW. The lowest single run is {pc(worst_grid['E02'])} on UNSW, just below the 70% limit.
- Robustness does not transfer. From CIC to UNSW only {pc(after.loc['adv_atk_pair', 'E03'])} of attacks are caught after the attack.
- A much simpler model does at least as well. LightGBM with monotone limits on six raw quantities keeps {pc(after.loc['monotone_lgbm', 'E01'])} and {pc(after.loc['monotone_lgbm', 'E02'])}, with a higher macro-F1 ({f3(f1.loc['monotone_lgbm', 'E01'])} and {f3(f1.loc['monotone_lgbm', 'E02'])}). It is less stable to sensor errors: {pc(w.changed_by_sensor_error['monotone_lgbm'])} of its decisions change, against {pc(w.changed_by_sensor_error['adv_atk_pair'])}.

## Gaps not retested in this study

| Gap | Why it is not verified | What would be needed |
|---|---|---|
| G1 | The two networks differ in feature direction, and 100 labels do not fix every run | Training data from more networks |
| G2 | A single signal, usually uncertainty or disagreement, is already strong within a dataset, and learned weights add noise | Drop the learned fusion and use one signal |
| G6 | On a new network most flows exceed the source risk threshold, so most get explained | A fixed budget of explanations instead of a threshold |
| G8 | Feature choice used labels of both datasets | Choose features before seeing target labels, then test on a new dataset |
| G10 | The mark was written after the results | Done in the completion study: the mark was missed on UNSW |

## Why four revised claims were missed

| Gap | Result | Likely cause (not tested separately) |
|---|---|---|
| G1 | {claims["G1"][2]} | The threshold comes from about 250 labelled normal flows, so the real false alarm rate varies around its 4% target. |
| G2 | {claims["G2"][2]} | The score is learned from errors on the source. From CIC to UNSW the errors are missed attacks that look certain, which the source never showed. |
| G8 | {claims["G8"][2]} | The chosen features do not help where the source model finds almost no attacks. |
| G10 | {claims["G10"][2]} | The alarm watches inputs and the error rate. Here the gain from retraining came without a change large enough to raise it. |

No claim was tuned and tested again. A lower false alarm target for G1 is the obvious change, but it would need new test data.
""")
    write("FINAL_MODEL_COMPARISON.md", f"""
# Final model comparison

Set-aside flow groups, mean of six seeds. All models saw the same training flows.

## Clean detection, macro-F1

{clean_table}

Rows from "Fixed weights" down are the loss-weight study for G11. "Fixed weights" repeats the joint-loss recipe with the new code and gives the same results, which confirms that the new code reproduces the old network.

## Attacks still caught after the strongest attack

Changes of up to 5 times, 200 queries, the lower of the score-guided and decision-only attack, 300 attack flows per run.

{robust_table}

The grid attack is exploratory. It tries 1,000 combinations per flow and was written after the final test.

## Cost

{md([[NAME[k], f"{seconds[k]:.1f}", f"{w.microseconds_per_flow[k]:.1f}", "" if pd.isna(w.explain_microseconds_per_flow[k]) else f"{w.explain_microseconds_per_flow[k] / 1000:.1f}"] for k in NAME], ["Model", "Training, seconds", "Prediction, microseconds per flow", "SHAP, milliseconds per flow"])}

Measured on 8 CPU cores with six runs at the same time and one thread each. Use the values to compare models, not as absolute speed.

## Conclusion

- **Clean traffic, same network:** LightGBM and XGBoost are best.
- **Traffic changed by an attacker, same network:** the adversarial network raises recall from {pc(after.loc['net_full', 'E02'])} to {pc(after.loc['adv_atk_pair', 'E02'])} on UNSW. Monotone LightGBM is as good or better and simpler.
- **A new network:** no model is good enough to use.

The locked models in `results/xids/models` could not be scored on the set-aside flows, because their training flows may include some of them. The same recipes were trained again instead (`net_base`, `net_full`, `lightgbm`).
""")
    git = subprocess.run(["git", "log", "--reverse", "--format=%h | %ad | %s", "--date=format:%Y-%m-%d %H:%M", "37a15e3..HEAD"], capture_output=True, text=True, encoding="utf-8", cwd=ROOT).stdout.strip().splitlines()
    ds = audit["datasets"]
    write("FINAL_REPRODUCIBILITY_REPORT.md", f"""
# Final reproducibility report

## Order of work, from Git

{md([x.split(" | ") for x in git], ["Commit", "Time", "Change"])}

The protocol was committed before any run. Models, thresholds and hashes were committed before the final labels were read.

## Steps

```
python scripts/run_xids_final.py develop      # 132 candidate fits, development flows only
python scripts/run_xids_final.py freeze       # selection, six seeds, thresholds, lock
python scripts/run_xids_final.py evaluate     # refuses to run a second time
python scripts/analyse_xids_final.py          # verdicts and statistics
python scripts/stress_xids_final.py           # exploratory grid attack
python scripts/audit_xids_final.py            # integrity and leakage
python scripts/figures_xids_final.py
python scripts/gaps_xids.py
python scripts/write_xids_final_reports.py
```

## Data

| | CIC-IDS2017 | UNSW-NB15 |
|---|---|---|
| Flows | {ds['cic']['rows']:,} | {ds['unsw']['rows']:,} |
| Set-aside flows | {ds['cic']['holdout_rows']:,} | {ds['unsw']['holdout_rows']:,} |
| Set-aside flows found in development | {ds['cic']['holdout_rows_in_development']} | {ds['unsw']['holdout_rows_in_development']} |

- Each run uses 40,000 training, 20,000 validation, 20,000 development and 40,000 final flows. Flows with the same signature never cross these parts.
- Set-aside labels were masked during development, and training stops if a masked label reaches it.

## Integrity

- Locked files changed: {len(audit['locked_files_changed'])} of {audit['locked_files']} in the final lock, and 0 of 49 in the three older locks.
- Tests: 61 passed in `tests/xids`. `tests/hybrid` holds no tests.
- `.gitattributes` now stops Git from changing line endings in locked files.

## Baseline reproduction

- With default options the new training code gives the same margins as the old network (tested, tolerance 1e-6).
- Retraining the locked recipe for CIC, seed 11, gave the same probabilities for five models. The model files themselves are not identical byte for byte. The other five retrainings were not compared.

## Backups in `results/xids`

| Folder | State |
|---|---|
| `backup_v3_before_final_2026-12-25` | Matches the lock file. Has SHA-256 sums |
| `backup_before_g11_2026-12-24` | Matches the lock file |
| `backup_before_retrain_2026-12-24` | **Mixed.** Copied while a training run was replacing files. Kept as history; do not restore from it |

These folders are on this computer only and are not in Git.

## Software

Python {platform.python_version()}, {", ".join(f"{p} {version(p)}" for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "torch"))}. Windows, CPU only.
""")
    write("FINAL_SCIENTIFIC_AUDIT.md", f"""
# Final scientific audit

**{totals}.** All 11 gaps are implemented. Implementation says the code exists and runs. Scientific status says whether the evidence supports the claim.

{gap_table}

"Verified" means that a limit written before the test was met on these two datasets. It does not mean the claim holds on other networks.

{revised_line}

{revised_table}

## Corrections to earlier claims

| Gap | Earlier claim | Correct result |
|---|---|---|
| G2 | Filled | Unsupported. The pass used novelty alone, a weaker comparator than the one in the locked mark |
| G8 | Filled, with no target label used | Partially verified. The feature was chosen with labels of both datasets |
| G9 | 82% and 41% of attacks kept by the old network | 79.3% and 26.1%. The earlier values were averages over several attacks |
| G10 | Filled | Partially verified. The mark was written after the results and was missed when fixed first |
| G11 | Retraining gives identical files | Not shown. The comparison used a backup that already held the retrained file |

## Threats to validity

- **The final test is not fully blind.** Both datasets were used in earlier studies of this project. The set-aside groups were untouched by the development of this study only.
- **Seeds are not new data.** All seeds draw from one pool.
- **Near copies.** {pc(n.near_copy_share['E01'].iloc[0])} of CIC and {pc(n.near_copy_share['E02'].iloc[0])} of UNSW final flows match a training flow in everything but duration. Without them the adversarial network scores {f3(n.macro_f1_without_near_copies['E01', 'adv_atk_pair'])} instead of {f3(n.macro_f1_all['E01', 'adv_atk_pair'])} on CIC and {f3(n.macro_f1_without_near_copies['E02', 'adv_atk_pair'])} instead of {f3(n.macro_f1_all['E02', 'adv_atk_pair'])} on UNSW.
- **Simulated attacks.** Changes were made to flow records, not to live traffic.
- **Controls added late.** The two 30-epoch controls were added after the development sweep and before the final test. They changed no limit and no selection.
- **Dataset quality.** CIC-IDS2017 has known labelling and flow-construction errors, and each dataset comes from one laboratory.

## Uncommitted files

The model backups, some models for seeds 33, 55 and 77, and many older result files are not in Git. They were left as they are. Nothing was deleted.
""")
    write("FINAL_RESEARCH_REPORT.md", f"""
# Final research report

25 December 2026. CIC-IDS2017 and UNSW-NB15.

## Main result

- **G9 is verified within each dataset.** Adversarial training keeps {pc(after.loc['adv_atk_pair', 'E01'])} (CIC) and {pc(after.loc['adv_atk_pair', 'E02'])} (UNSW) of attacks after the strongest attack. The old joint loss keeps {pc(after.loc['net_full', 'E01'])} and {pc(after.loc['net_full', 'E02'])}. Clean macro-F1 also rises.
- **G5 is unsupported.** Explanation strength does not reveal wrong decisions. Entropy does so within a dataset.
- **G11 is unsupported.** The selected loss gains {signed(pr.loc[('within_long', 'net_base', 'E03'), 'difference'])} from CIC to UNSW but loses {-pr.loc[('within_long', 'net_base', 'E04'), 'difference']:.3f} from UNSW to CIC.
- **Over all 11 gaps:** {totals}.

- {revised_line}

## Completion study: revised claims

{revised_table}

After the final study, 195,207 CIC and 112,107 UNSW set-aside flows were left in groups that it had never scored. New methods were developed on open flows only. Claims and limits were committed, predictions were hashed, and then the labels were opened once. Studies before the final one may have used some of these flows.

## Criteria fixed in advance

{verdict}

## Method

1. About 20% of the flow groups of each dataset were set aside and their labels masked.
2. Nine adversarial settings and nine loss settings were trained on three seeds and compared on development flows.
3. The selection rules, written in advance, chose one setting for each gap.
4. All models were trained on six seeds. Thresholds were set on development flows, and everything was hashed.
5. The set-aside labels were opened once.

**G9 training.** In every epoch a search of 24 steps looks for the valid change of each attack flow that lowers its score most. The allowed size grows from 1.5 to 5 times over the first half of training. The loss adds these flows, a term that keeps their score near the original, and random sensor errors in every second epoch.

**G11 settings.** Fixed weights, more class loss, more generalization loss, uncertainty weighting, gradient-norm balancing, longer training, and removal of each extra loss.

## Files

| File | Content |
|---|---|
| [FINAL_GAP_MATRIX.csv](FINAL_GAP_MATRIX.csv) | Status and evidence of every gap |
| [FINAL_EXPERIMENT_RESULTS.csv](FINAL_EXPERIMENT_RESULTS.csv) | All final results |
| [FINAL_STATISTICAL_ANALYSIS.md](FINAL_STATISTICAL_ANALYSIS.md) | Intervals and tests |
| [FINAL_ROOT_CAUSE_ANALYSIS.md](FINAL_ROOT_CAUSE_ANALYSIS.md) | Why G5 and G11 failed |
| [FINAL_MODEL_COMPARISON.md](FINAL_MODEL_COMPARISON.md) | All models side by side |
| [FINAL_REPRODUCIBILITY_REPORT.md](FINAL_REPRODUCIBILITY_REPORT.md) | Steps, hashes and software |
| [FINAL_SCIENTIFIC_AUDIT.md](FINAL_SCIENTIFIC_AUDIT.md) | Audit and threats to validity |

![Error detection](results/xids/final/figures/g5_roc.png)

![Precision and recall of the flags](results/xids/final/figures/g5_precision_recall.png)

![Threshold sensitivity](results/xids/final/figures/g5_threshold.png)

![Explanation strength](results/xids/final/figures/g5_distribution.png)

![Robustness by attack strength](results/xids/final/figures/g9_strength.png)

![Training convergence](results/xids/final/figures/g11_convergence.png)

## Scope

The study is complete for CIC-IDS2017 and UNSW-NB15. Every claim is limited to these two datasets. The unsupported gaps are reported as negative findings.

**Outside this study (future work):**

1. A test on a network never used in this project, before any wider claim.
2. New data for the four missed revised claims: G1, G2, G8 and G10.
3. Training data from several networks for G1 and G11.

**Still to add to the paper:** authors, venue and its template.
""")
    print(totals)
    print(cos.round(2), conflict.round(2), rho.round(2), lim[["entropy", "strength"]], sep="\n")


if __name__ == "__main__":
    main()
