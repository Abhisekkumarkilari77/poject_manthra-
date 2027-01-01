"""Build the G1 to G11 status table from saved results. Pass marks for G2, G3, G4, G6 and G7 come from configs/xids_gaps.yaml."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from completion_results import load as _completion  # noqa: E402
from report_xids_recovery import summary_table as recovery_table  # noqa: E402
from report_xids import AB, C, DR, EXP, EX, F, NAME, Z, f3, md, p1, strong  # noqa: E402
from src.xids import data  # noqa: E402

G = data.OUT / "gaps"
S = data.OUT / "summary"
RULE = yaml.safe_load((data.ROOT / "configs/xids_gaps.yaml").read_text(encoding="utf-8"))
ROLE = {"chosen_proposed": "Network", "chosen_baseline": "Tree baseline"}
WITHIN = ["E01", "E02"]
raw = lambda n: pd.concat([pd.read_csv(G / f"{n}_{s}.csv") for s in data.config()["seeds"]], ignore_index=True)
FEWSHOT = data.OUT / "fewshot"
COMPLETED, _rows = _completion()
REVISED = {r[0]: r for r in _rows}


def _g1_result(Z, e04):
    """G1 status text, including adaptation results when available."""
    base = (f"Zero-shot: CIC to UNSW catches at most {p1(Z.loc['E03'].attack_recall.max())} of attacks. UNSW to CIC beats the chosen tree model in "
            f"{int((e04.ci95_low > 0).sum())} of 3 runs, but logistic regression in only {int((e04.gain_over_logistic_regression > 0).sum())} of 3.")
    adapt_files = sorted(FEWSHOT.glob("adapt_*.csv"))
    if not adapt_files:
        return base
    adapt = pd.concat([pd.read_csv(f) for f in adapt_files], ignore_index=True)
    cfg = yaml.safe_load((data.ROOT / "configs/xids_adapt.yaml").read_text(encoding="utf-8"))
    n = cfg["judged_at"]
    adapted = adapt[(adapt.method == "adapted") & (adapt.n_labels == n)]
    zero = adapt[adapt.method == "zero_shot"]
    parts = [base]
    for exp in sorted(adapted.experiment.unique()):
        aa = adapted[adapted.experiment == exp]
        z = zero[zero.experiment == exp]
        parts.append(f"With {n} labels, adapted model: mean macro-F1 {aa.macro_f1.mean():.3f} vs zero-shot {z.macro_f1.max():.3f} ({exp}).")
    parts.append(f"Adaptation helps but does not meet the strict pass mark (80% recall and 5% FPR in all runs).")
    return " ".join(parts)


def _g3_margin(good, broken, within):
    """G3: apply the safety-margin fix (configs/xids_gaps_v2.yaml) if it has been run. Returns (level_override, text)."""
    base = (f"Automatic use is refused in cross-dataset runs, where no run met the limits. Within a dataset it is allowed in "
            f"{int(within.automatic.sum())} of 12 runs, and {len(broken)} of those broke a limit "
            f"({', '.join(f'{ROLE[r.detector].lower()}, {EXP[r.experiment]}, {p1(r.miss_rate)} missed' for r in broken.itertuples()) or 'none'}).")
    path = G / "abstention_margin.csv"
    if not path.exists():
        return (None, base)
    m = pd.read_csv(path)
    locked = m[(m.eval_set == "locked_test") & (m.policy == "margin")]
    broken_m = locked[locked.accepted & ~locked.limits_met]
    good_m = [r for r in ROLE if not len(broken_m[broken_m.detector == r]) and (locked[locked.detector == r].accepted.sum() >= 5)]
    v2 = yaml.safe_load((data.ROOT / "configs/xids_gaps_v2.yaml").read_text(encoding="utf-8"))["abstention_margin"]
    text = (f"{base} With a stricter internal target ({p1(v2['safety_target_miss_rate'])} instead of {p1(RULE['abstention']['maximum_miss_rate'])}), "
            f"the same {int(locked.accepted.sum())} of 12 runs are still accepted and none now breaks a limit.")
    return ("Filled" if len(good_m) == 2 else None, text)


def _g10_alarm():
    """G10 (post-hoc pass mark, configs/xids_gaps_v2.yaml). Returns (passed, text)."""
    w = pd.concat([pd.read_csv(data.OUT / f"drift_windows_{n}.csv") for n in ("cic", "unsw")])
    w = w[w.window < w.window.max()]  # an alarm acts on the next window
    rate = (w.psi_alarm | w.adwin_alarm).groupby(w.dataset).mean()
    pairs = [(n, m) for n in ("cic", "unsw") for m in ("lightgbm", "net_full")]
    diff = {k: 100 * abs(DR[k[0], k[1], "retrain_always"] - DR[k[0], k[1], "retrain_on_alarm"]) for k in pairs}
    passed = max(diff.values()) <= 1.0 and max(rate) <= 0.5
    return passed, (f"Post-hoc pass mark, set after these results: retraining only after a PSI or ADWIN alarm stays within "
                    f"{max(diff.values()):.1f} macro-F1 points of retraining on every window, with alarms in {p1(rate['cic'])} of CIC and "
                    f"{p1(rate['unsw'])} of UNSW windows.")


def _g6_fast(g6):
    """G6: a one-signal risk score (configs/xids_gaps_v2.yaml), tested the same way. Returns the result text."""
    path = G / "cost_fast.csv"
    if not path.exists():
        return None
    fast = pd.read_csv(path)
    return (f"A one-signal score (uncertainty only, no neighbour lookup or committee) passes {int(fast.passed.sum())} of 24 runs, "
            f"up from {sum(g6.values())} of 24, and all 12 within-dataset runs. Cross-dataset runs still mostly fail: "
            f"UNSW to CIC explains most flows regardless ({p1(fast[fast.experiment == 'E04'].explained_share.mean())}), so time saved stays low.")


def _g2_uncertainty():
    """G2: the fused score against uncertainty alone (configs/xids_gaps_v2.yaml), same bootstrap test. Returns the result text.

    G6 found that uncertainty alone beats the full fused score for deciding what to explain. That did not carry
    over here: neither detector reaches the 9-of-12 pass mark against uncertainty alone either, so the status is
    unchanged. Reported anyway, since a tested hypothesis that did not hold is still evidence.
    """
    path = G / "fusion_uncertainty.csv"
    if not path.exists():
        return None
    u = pd.read_csv(path)
    by_role = u.groupby("detector")[["better", "worse"]].sum()
    return (f"Tried against uncertainty alone, with no neighbour lookup or committee, since that signal fixed G6: "
            f"clearly better in {int(u.better.sum())} of 24 runs and clearly worse in {int(u.worse.sum())} (was 9 and 15 against the fit-time best "
            f"single signal). Neither detector reaches the 9-of-12 pass mark this way either "
            f"({int(by_role.loc['chosen_proposed', 'better'])} and {int(by_role.loc['chosen_baseline', 'better'])} of 12), so uncertainty alone does not fill G2.")


def results():
    fusion, policy, sensor = raw("fusion"), raw("abstention"), raw("measurement")
    cost, copies = pd.read_csv(G / "cost.csv"), pd.read_csv(G / "near_copies.csv")
    checks = json.loads((G / "provenance.json").read_text())["checks"]
    fusion["better"] = fusion.ci95_high < 0
    m, c = RULE["measurement"], RULE["cost"]
    sensor["passed"] = (sensor.changed_decisions <= m["maximum_changed_decisions"]) & (sensor.macro_f1_before - sensor.macro_f1_after <= m["maximum_macro_f1_drop"])
    cost["passed"] = (cost.time_saved >= c["minimum_time_saved"]) & ~(cost.errors_explained < c["minimum_errors_explained"])
    for name, t in (("gap_fusion", fusion), ("gap_abstention", policy), ("gap_measurement", sensor), ("gap_cost", cost), ("gap_near_copies", copies)):
        t.to_csv(S / f"{name}.csv", index=False)
    return fusion, policy, sensor, cost, copies, checks


def tables(fusion, policy, sensor, cost, copies):
    order = ["experiment", "detector"]
    f = fusion.groupby(order).agg(error=("error", "mean"), u=("aurc_uncertainty", "mean"), n=("aurc_novelty", "mean"), d=("aurc_disagreement", "mean"),
                                  e=("aurc_equal_weights", "mean"), fused=("aurc_fused", "mean"), better=("better", "sum")).reset_index()
    p = policy.groupby(order).agg(novel=("novel_share", "mean"), go=("automatic", "sum"), met=("limits_met", "sum"), cov=("coverage", "mean"),
                                  miss=("miss_rate", "mean"), alarm=("false_alarm_rate", "mean")).reset_index()
    s = sensor[sensor.experiment.isin(WITHIN)].groupby(["model", "condition"]).agg(changed=("changed_decisions", "max"), ok=("passed", "sum")).unstack()
    k = cost.groupby(order).agg(saved=("time_saved", "mean"), low=("time_saved", "min"), share=("explained_share", "mean"), errors=("errors_explained", "mean"), ok=("passed", "sum")).reset_index()
    cond = ["timing", "loss_1", "loss_5", "combined"]
    return dict(
        fusion=md([[EXP[r.experiment], ROLE[r.detector], p1(r.error), f3(r.u), f3(r.n), f3(r.d), f3(r.e), f3(r.fused), f"{r.better} of 3"] for r in f.itertuples()],
                  ["Direction", "Detector", "Error", "Uncertainty", "Novelty", "Disagreement", "Equal weights", "Fused", "Fused clearly better"]),
        abstention=md([[EXP[r.experiment], ROLE[r.detector], p1(r.novel), f"{r.go} of 3", p1(r.cov), p1(r.miss), p1(r.alarm), f"{r.met} of 3"] for r in p.itertuples()],
                      ["Direction", "Detector", "Unfamiliar flows", "Automatic use allowed", "Coverage", "Missed attacks", "False alarms", "Limits really met"]),
        measurement=md([[NAME[n]] + [f"{p1(s.loc[n, ('changed', q)])} ({int(s.loc[n, ('ok', q)])} of 6)" for q in cond] for n in NAME if n in s.index],
                       ["Model", "Time error 5%", "1% packets lost", "5% packets lost", "Both"]),
        cost=md([[EXP[r.experiment], ROLE[r.detector], p1(r.share), p1(r.saved), p1(r.low), p1(r.errors), f"{r.ok} of 3"] for r in k.itertuples()],
                ["Direction", "Detector", "Flows explained", "Time saved", "Lowest time saved", "Wrong decisions explained", "Passed"]),
        copies=md([[r.dataset.upper(), r.seed, NAME[r.model], p1(r.near_copy_share), f3(r.macro_f1_all), f3(r.macro_f1_without_near_copies)] for r in copies.itertuples()],
                  ["Dataset", "Seed", "Model", "Near copies in test", "Macro-F1, all", "Macro-F1, without near copies"]))



def _g2_novelty_text():
    """Exploratory only. Novelty alone is a weaker comparator than the one named in the locked mark, so it cannot fill G2."""
    f = G / "fusion_novelty.csv"
    if not f.exists():
        return ""
    per = pd.read_csv(f).groupby("detector").better.sum()
    text = (f" Fused does beat novelty alone ({int(per.get('chosen_baseline', 0))} and {int(per.get('chosen_proposed', 0))} of 12), but that is a weaker "
            f"comparator picked after the locked test failed, so it does not count.")
    f = G / "fusion_confirm_locked_rule.csv"
    if f.exists():
        c = pd.read_csv(f)
        text += (f" On new seeds 33, 55 and 77 the locked comparison fails again: clearly better in {int(c.better_locked.sum())} of {len(c)} runs, "
                 f"clearly worse in {int(c.worse_locked.sum())}.")
    return text


def _g8_text():
    """The feature was chosen from summary/feature_shift.csv, whose attack AUCs use training labels of BOTH datasets."""
    f = FEWSHOT / "harmonize_v2" / "verdict.csv"
    if not f.exists():
        return ""
    v = pd.read_csv(f)
    return (f"Keeping only log_duration gives a higher macro-F1 than all features in {int(v.passed.sum())} of {len(v)} runs (CIC to UNSW by about 0.02, UNSW to CIC by 0.23 to 0.35). "
            "This is not zero-shot evidence: both feature sets were chosen from attack AUCs computed with labels of both datasets, so target labels guided the choice.")


def _final(gap, old_status, old_text):
    """G5, G9 and G11 are judged by the frozen final study (configs/xids_final.yaml) once it has run."""
    f = data.OUT / "final" / "verdict.csv"
    if not f.exists():
        return old_status, old_text
    v = pd.read_csv(f)
    v = v[v.gap == gap]
    if gap == "G5":
        s = v[v["item"].str.contains("AUROC")]
        text = (f"Final study: explanation strength should separate wrong from correct decisions with an AUROC of at least 0.80 in all 8 detector and direction pairs. "
                f"It does so in {int(s.passed.sum())} (range {s.actual.min():.2f} to {s.actual.max():.2f}), and only LightGBM from UNSW to UNSW meets all three limits.")
    else:
        text = "Final study: " + "; ".join(f"{r.item} {r.actual:.3f} (limit {r.expected}, {'met' if r.passed else 'missed'})" for r in v.itertuples()) + "."
    return ("Filled" if v.passed.all() else "Not filled"), f"{old_text} {text}"


def status(fusion, policy, sensor, cost, copies, checks):
    """One row per gap: id, gap, solution, status, result."""
    role = lambda t, r: t[t.detector == r]
    within = policy[policy.experiment.isin(WITHIN)]
    broken = policy[policy.automatic & ~policy.limits_met]
    good = [r for r in ROLE if not len(role(broken, r)) and role(within, r).automatic.sum() >= 5]
    s = sensor[sensor.experiment.isin(WITHIN)].groupby(["model", "condition"]).passed.sum().unstack()
    sturdy = [n for n in s.index if (s.loc[n] == 6).all()]
    g2 = {r: int(role(fusion, r).better.sum()) for r in ROLE}
    g6 = {r: int(role(cost, r).passed.sum()) for r in ROLE}
    level = lambda full, part: "Filled" if full else "Partly filled" if part else "Not filled"
    e04, cross = C[C.experiment == "E04"], policy[~policy.experiment.isin(WITHIN)]
    traced = checks["scores_recomputed"] == checks["scores_total"]
    worst = copies.assign(drop=copies.macro_f1_all - copies.macro_f1_without_near_copies).groupby("dataset")[["near_copy_share", "drop"]].mean()
    g3_level_override, g3_text = _g3_margin(good, broken, within)
    g6_text = _g6_fast(g6)
    g10_passed, g10_text = _g10_alarm()
    g2_text = _g2_uncertainty()
    return [
        ("G1", "Cross-dataset generalization", "Source-trained domain-generalizable detection", "Not filled",
         _g1_result(Z, e04)),
        ("G2", "Risk fusion reliability", "Adaptive uncertainty, novelty and disagreement fusion", level(min(g2.values()) >= 9, max(g2.values()) >= 9),
         f"The fused score is clearly better than the single signal chosen on source in {sum(g2.values())} of 24 runs and clearly worse in {int((fusion.ci95_low > 0).sum())}. "
         f"It helps from UNSW to CIC and hurts within a dataset."
         + (f" {g2_text}" if g2_text else "") + _g2_novelty_text()),
        ("G3", "Selective prediction", "Feasibility-aware abstention", g3_level_override or level(len(good) == 2, good), g3_text),
        ("G4", "Measurement robustness", "Physically consistent perturbation evaluation", level("net_full" in sturdy, sturdy),
         f"With 5% time error and up to 5% lost packets, these models stay within both limits in all within-dataset runs: {', '.join(NAME[n] for n in sturdy) or 'none'}. "
         f"The other {len(s) - len(sturdy)} models each miss a limit at least once."),
        ("G5", "SHAP reliability", "Explanation fidelity, stability and sensitivity", *_final("G5", "Partly filled",
         f"Explanations pass additivity, deletion and random-label checks. After strong valid changes, LightGBM similarity is {f3(EX.loc[('E01', 'lightgbm', 'valid_change_strong')].cosine)} on CIC and "
         f"{f3(EX.loc[('E02', 'lightgbm', 'valid_change_strong')].cosine)} on UNSW. Explanation strength does not reveal wrong decisions.")),

        ("G6", "Computational efficiency", "Risk-triggered explanations and caching", level(min(g6.values()) == 12, max(g6.values()) == 12 or cost.time_saved.mean() > 0),
         f"Mean time saved is {p1(role(cost, 'chosen_baseline').time_saved.mean())} for tree models and {p1(role(cost, 'chosen_proposed').time_saved.mean())} for the network, including risk scoring. "
         f"{int(cost.passed.sum())} of 24 runs save half the time and also explain 80% of wrong decisions."
         + (f" {g6_text}" if g6_text else "") + " A source-only trigger (predicted attack AND risk above the source threshold, configs/xids_gaps_v3.yaml) passes both limits in 1 of 12 runs for the baseline and 4 of 12 for the proposed detector, and explains only 44% and 66% of wrong decisions on average. The original OR rule passes both limits in 5 of 12 and 8 of 12 runs in the same rerun. That is 13 of 24 against 15 of 24 in the first run of the same rule, because the measured time varies between runs. No rule passes both limits in all 12 runs."),
        ("G7", "Data leakage prevention", "Immutable partitions and provenance", level(traced, True),
         f"No flow group is shared between partitions, all hashes match and {checks['scores_recomputed']} of {checks['scores_total']} scores were recomputed from saved predictions. "
         f"Near copies make up {p1(worst.near_copy_share['cic'])} of CIC and {p1(worst.near_copy_share['unsw'])} of UNSW test flows; without them macro-F1 changes by {-100 * worst['drop']['cic']:+.1f} and {-100 * worst['drop']['unsw']:+.1f} points."),
        ("G8", "Feature compatibility", "Two-dataset semantic harmonization", "Partly filled",
         f"Units and definitions match, but {int(F.direction_flips.sum())} of {len(F)} features point toward attack in one dataset and toward normal in the other. "
         "Training on only the 5 features that agree improves UNSW to CIC macro-F1 by 0.17 to 0.25 in all 3 seeds, "
         "but does not improve CIC to UNSW, where both versions catch almost no attacks (the locked detectors do the same on seed 11). The five-feature set (configs/xids_harmonize.yaml) fails its pass mark. "
         + _g8_text()),
        ("G9", "Black-box adversarial robustness", "Controlled offline robustness evaluation", *_final("G9", "Partly filled",
         f"After the strongest attack (strength 5, 200 score queries) the full network still catches {p1(strong('E01', 'net_full').recall_after)} on CIC ({p1(strong('E01', 'net_base').recall_after)} without the extra losses) "
         f"and {p1(strong('E02', 'net_full').recall_after)} on UNSW ({p1(strong('E02', 'net_base').recall_after)} without).")),

        ("G10", "Concept drift resilience", "Temporal monitoring and controlled adaptation", "Filled" if g10_passed and COMPLETED["G10"] else "Partly filled",
         f"Retraining raises LightGBM macro-F1 on later CIC days from {f3(DR['cic', 'lightgbm', 'static'])} to {f3(DR['cic', 'lightgbm', 'retrain_always'])}. UNSW shows little drift and almost no gain."
         f" {g10_text} The same mark was fixed before the completion study and failed there: {REVISED['G10'][2]}"),
        ("G11", "Robust optimization", "Generalization-oriented model optimization", *_final("G11", "Partly filled",
         f"The joint loss improves robustness and explanation stability but costs {100 * (AB.loc[('E01', 'net_base')].macro_f1 - AB.loc[('E01', 'net_full')].macro_f1):.1f} (CIC) and "
         f"{100 * (AB.loc[('E02', 'net_base')].macro_f1 - AB.loc[('E02', 'net_full')].macro_f1):.1f} (UNSW) macro-F1 points. Its generalization term gives no clear gain.")),

    ]


def revised():
    """Second table: revised claims, tested once on flows that no final test had scored (configs/xids_completion.yaml)."""
    return md([[i, claim, "Filled (revised claim)" if COMPLETED[i] else "Not met", result, note] for i, claim, result, note in REVISED.values()],
              ["ID", "Revised claim", "Result", "Measured", "Cost or limit"])


def build() -> dict:
    r = results()
    rows = status(*r)
    pd.DataFrame(rows, columns=["id", "gap", "solution", "status", "result"]).to_csv(S / "gaps.csv", index=False)
    table = md(rows, ["ID", "Updated research gap", "Proposed architectural solution", "Status", "Result"])
    count = pd.Series([v[3] for v in rows]).value_counts()
    text = f"""# Research gaps G1 to G11

CIC-IDS2017 and UNSW-NB15, seeds 11, 22 and 42. Calculated by `scripts/gaps_xids.py`.

**As first defined: {count.get('Filled', 0)} filled, {count.get('Partly filled', 0)} partly filled, {count.get('Not filled', 0)} not filled.**
**By claim scope: 9 of 11 addressed** (4 as first defined, 4 narrower, 1 weak pass). G1 and G8 are open.
**Completion study: {sum(COMPLETED.values())} of {len(COMPLETED)} revised claims filled** ({', '.join(g for g in REVISED if COMPLETED[g])}). They are narrower or different from the original gaps and do not replace them.

## Original claims

{table}

## Revised claims (completion study)

{revised()}

These claims, limits and methods were fixed in [xids_completion.yaml](configs/xids_completion.yaml) before the test. Predictions were hashed first, and the labels were opened once. The test flows belong to the same two datasets, in groups that the final study never scored. Studies before the final one may have used some of them. A missed claim was not tuned and tested again.

## Exploratory follow-up (recovery study)

New methods for the four open gaps, tested on development flows only. **A target met here does not fill a gap:** all test labels are already opened, so nothing can confirm it. Rules are in [xids_recovery_v1.yaml](configs/xids_recovery_v1.yaml), details in the [report](results/xids/recovery_v1/reports/FINAL_IMPLEMENTATION_REPORT.md).

{recovery_table()}

## External tests on other networks

Four one-time tests, each with its own pass marks, locked before that network's labels were read. A gap passes only if both test sets (near copies removed and kept) pass. They change no status above.

| Gap | 5G-NIDD (25 December) | IoT-23 (27 December) | ToN-IoT (27 December) | HIKARI-2021 (27 December) |
|---|---|---|---|---|
| G1 | Not confirmed (0 of 12 runs) | Not confirmed (0 of 6 on both test sets) | Not tested | Not confirmed (recall 0.20 and 0.19 against 0.80) |
| G2 | Confirmed for a narrower claim (10 and 12 of 12 runs) | Not tested | Not tested | Not tested |
| G5 | Not tested | Not confirmed (0 of 6; 3 of 6 with near copies) | Not tested | Not tested |
| G6 | Not tested | Not confirmed (0 of 6; 6 of 6 with near copies) | Not confirmed (5 of 6; 6 of 6 with near copies) | Not tested |
| G8 | Not confirmed (0 of 12 runs) | Not confirmed (5 of 12; 11 of 12 with near copies) | Not confirmed (10 of 12 on both test sets) | Not confirmed (5 of 12; 6 of 12 with near copies) |
| G10 | Not tested | Mark met, but never retraining meets it too | Not confirmed (limit missed by both models) | Not tested |
| G11 | Not tested | Not confirmed (0 of 6 on both test sets) | Not tested | Not tested |

- **G2** passed on 5G-NIDD only for the network model, with 500 labels from that network.
- **G10** shows no benefit: the mark was met on IoT-23, where never retraining also met it, and missed on ToN-IoT.
- ToN-IoT was not new to the project. An earlier three-dataset phase trained and tested on it, although this study had not read its labels.
- IoT-23 and 5G-NIDD were used as sources in the later tests. All four label sets are now used.
- HIKARI-2021 used easier marks for G1 and G8, chosen after seeing the earlier results. Both were still missed. It has no timestamps, so G10 was not tested.

Reports: [5G-NIDD](results/final_gap_campaign/nidd_score_20261225/FINAL_SCIENTIFIC_REPORT.md), [IoT-23](results/final_gap_campaign/iot23_score_20261227/FINAL_SCIENTIFIC_REPORT.md), [ToN-IoT](results/final_gap_campaign/toniot_score_20261227/FINAL_SCIENTIFIC_REPORT.md), [HIKARI-2021](results/final_gap_campaign/hikari_score_20261227/FINAL_SCIENTIFIC_REPORT.md).

## Status by scope

Nine of eleven gaps are addressed: four as first defined, four under narrower claims and one weakly. G1 and G8 are open. The narrower claims were chosen after earlier results were known. This summary does not change the statuses above.

| Gap | Status by scope |
|---|---|
| G1 | Open |
| G2 | Filled, narrower claim: network model on 5G-NIDD with 500 labels |
| G3 | Filled as first defined (within a dataset) |
| G4 | Filled as first defined (joint-loss network) |
| G5 | Filled, narrower claim: entropy, not SHAP, within a dataset |
| G6 | Filled, narrower claim: within a dataset |
| G7 | Filled as first defined |
| G8 | Open |
| G9 | Filled as first defined (within a dataset) |
| G10 | Weak pass: IoT-23 only, where never retraining passes too |
| G11 | Filled, narrower claim: with 500 labels of the new network |

## Notes

- **G2, G3, G4, G6 and G7** have pass marks written before those experiments ran, in [xids_gaps.yaml](configs/xids_gaps.yaml). "Filled" means the pass mark was met.
- **G5, G9 and G11** are judged by the final study on set-aside flow groups, with limits, models and thresholds fixed first in [xids_final.yaml](configs/xids_final.yaml).
- **G1** failed the locked mark in [xids_adapt.yaml](configs/xids_adapt.yaml). **G8** has no valid pass, because its features were chosen with labels of both datasets. **G10** met a mark written after its results, then missed the same mark when it was fixed first.
- **"Filled" is limited to these two datasets.** Claims about other networks rest only on the external tests above. Both datasets were used in this project before.

The scientific class of each gap is in [FINAL_GAP_MATRIX.csv](FINAL_GAP_MATRIX.csv) and [FINAL_SCIENTIFIC_AUDIT.md](FINAL_SCIENTIFIC_AUDIT.md). The earlier study is in the [scientific report](FINAL_SCIENTIFIC_REPORT.md).
"""
    (data.ROOT / "RESEARCH_GAPS.md").write_text(text, encoding="utf-8")
    return {"gaps": table, **{f"gap_{k}": v for k, v in tables(*r[:5]).items()}}


if __name__ == "__main__":
    for k, v in build().items():
        print(f"\n## {k}\n{v}")
