"""Build docs/PAPER_IEEE_PROVISIONAL.html and .pdf (two-column, US Letter). Results are read from results/xids/final.

    python scripts/build_paper.py
"""
import subprocess
import sys
from pathlib import Path

import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, DOC = ROOT / "results/xids/final", ROOT / "docs"
EXP = {"E01": "C→C", "E02": "U→U", "E03": "C→U", "E04": "U→C"}
read = lambda n: pd.read_csv(OUT / f"{n}.csv")
c, g, p = read("summary_clean").set_index(["model", "experiment"]), read("summary_g5").set_index(["experiment", "detector", "signal"]), read("summary_pairs").set_index(["model", "reference", "experiment"])
w = read("summary_strongest_attack")
after = w[w.strength == 5].groupby(["model", "experiment"]).recall_after.mean()
grid = read("exploratory_grid_attack").groupby(["model", "experiment"]).recall_after_grid.agg(["mean", "min"])
near = read("near_copies").groupby("experiment").near_copy_share.mean()
v = read("verdict")
f1 = lambda m, e: f"{c.loc[(m, e), 'macro_f1']:.3f}"
pc = lambda x: f"{100 * x:.1f}%"
d = lambda m, r, e: f"{p.loc[(m, r, e), 'difference']:+.3f}".replace("-", "−")
au = lambda e, m, s: f"{g.loc[(e, m, s), 'auroc']:.3f}"


def table(caption, head, rows):
    return (f"<table><caption>{caption}</caption><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</table>")


t_clean = table("TABLE I<br>Clean macro-F1, mean of six seeds. C = CIC, U = UNSW", ["Model", *EXP.values()], [[n, *[f1(m, e) for e in EXP]] for m, n in (
    ("lightgbm", "LightGBM"), ("xgboost", "XGBoost"), ("logistic_regression", "Logistic regr."), ("net_base", "Plain net, 12 ep."), ("net_base_long", "Plain net, 30 ep."),
    ("net_full", "Joint loss, 12 ep."), ("net_full_long", "Joint loss, 30 ep."), ("adv_atk_pair", "Adversarial"), ("within_long", "Class-heavy, 30 ep."), ("monotone_lgbm", "Monotone trees"))])
t_rob = table("TABLE III<br>Attacks still caught after changes of up to 5×", ["Model", *EXP.values(), "Grid C→C", "Grid U→U"], [[n, *[pc(after[m, e]) for e in EXP], *[pc(grid.loc[(m, e), "mean"]) for e in ("E01", "E02")]] for m, n in (
    ("lightgbm", "LightGBM"), ("net_base", "Plain net"), ("net_full", "Joint loss"), ("net_full_long", "Joint, 30 ep."), ("adv_atk_pair", "Adversarial"), ("monotone_lgbm", "Monotone trees"))])
t_err = table("TABLE IV<br>AUROC for detecting wrong decisions", ["Direction", "Detector", "SHAP strength", "Entropy", "Novelty", "Disagr."],
              [[EXP[e], n, *[au(e, m, s) for s in ("strength", "entropy", "novelty", "disagreement")]] for e in EXP for m, n in (("lightgbm", "LightGBM"), ("net_full", "Network"))])
t_loss = table("TABLE V<br>Macro-F1 change from the plain 12-epoch network", ["Loss setting", *EXP.values()], [[n, *[d(m, "net_base", e) for e in EXP]] for m, n in (
    ("full_fixed", "Fixed weights"), ("within_heavy", "Class loss ×4"), ("cross_heavy", "Gen. loss ×4"), ("adaptive", "Uncertainty weights"), ("gradnorm", "Gradient-norm"), ("ablate_gen", "No gen. loss"),
    ("ablate_rob", "No rob. loss"), ("ablate_exp", "No expl. loss"), ("within_long", "<b>Class ×4, 30 ep.</b>"), ("net_base_long", "Plain, 30 ep."))])
dev = read("dev_candidates").groupby(["model", "source"])[["macro_f1", "recall_after"]].mean()
opts = {"adv_b1": "β=1", "adv_b3": "β=3", "adv_b1_long": "β=1, 30 ep.", "adv_b3_long": "β=3, 30 ep.", "adv_pair": "α=0, λ=0.1, 30 ep.", "adv_b3_noise": "α=0, β=3, noise, 30 ep.",
        "adv_atk": "Attacks only, 30 ep.", "adv_atk_b3": "Attacks only, β=3, noise", "adv_atk_pair": "<b>Attacks only, λ=0.1, noise</b>"}
t_dev = table("TABLE II<br>Development results for the adversarial settings", ["Setting", "F1, C", "F1, U", "Caught, C", "Caught, U"],
              [[n, *[f"{dev.loc[(m, x), 'macro_f1']:.3f}" for x in ("cic", "unsw")], *[pc(dev.loc[(m, x), 'recall_after']) for x in ("cic", "unsw")]] for m, n in {"net_full": "Joint loss, random changes", **opts}.items()])
sec = read("fit_seconds").groupby("model").fit_seconds.mean()
us = c[c.index.get_level_values(1).isin(["E01", "E02"])].groupby(level=0)[["microseconds_per_flow", "explain_microseconds_per_flow"]].mean()
t_cost = table("TABLE VII<br>Cost per model", ["Model", "Training (s)", "Prediction (µs/flow)", "SHAP (ms/flow)"], [[n, f"{sec[m]:.1f}", f"{us.microseconds_per_flow[m]:.1f}", "–" if pd.isna(us.explain_microseconds_per_flow[m]) else f"{us.explain_microseconds_per_flow[m] / 1000:.1f}"] for m, n in (
    ("lightgbm", "LightGBM"), ("monotone_lgbm", "Monotone trees"), ("net_full", "Joint loss, 12 ep."), ("net_full_long", "Joint loss, 30 ep."), ("adv_atk_pair", "Adversarial"))])
SUM = ROOT / "results/xids/summary"
dr = pd.read_csv(SUM / "drift_strategies.csv")
hist = read("dev_training_history").query("model == 'full_fixed'").groupby("source")
norm, cos = hist[["norm_class", "norm_generalization", "norm_robustness", "norm_explanation"]].mean(), hist[["cos_generalization", "cos_robustness", "cos_explanation"]].mean()
t_grad = table("TABLE VI<br>Gradients in joint training, mean over epochs", ["Loss term", "Norm, C", "Norm, U", "Cosine, C", "Cosine, U"],
               [[n, f"{norm.loc['cic', 'norm_' + k]:.2f}", f"{norm.loc['unsw', 'norm_' + k]:.2f}", *(["–", "–"] if k == "class" else [f"{cos.loc[q, 'cos_' + k]:+.2f}".replace("-", "−") for q in ("cic", "unsw")])] for k, n in (
                   ("class", "Class"), ("generalization", "Generalization"), ("robustness", "Robustness"), ("explanation", "Explanation"))])
sys.path.insert(0, str(Path(__file__).parent))
from completion_results import load as completion  # noqa: E402
from report_xids_recovery import load as recovery  # noqa: E402
rec = recovery()
passed, revised = completion()
KEEP = {r[0]: r for r in revised}
q = lambda n: pd.read_csv(ROOT / f"results/xids/completion/{n}.csv")
r1, r2, r5, r6, r8 = (q(n) for n in ("g1", "g2", "g5", "g6", "g8"))
r1 = r1[r1.method == "pooled"].groupby(["experiment", "seed"])[["attack_recall", "fpr"]].mean()
r5 = r5[r5.experiment.isin(["E01", "E02"])].groupby(["experiment", "detector"])[["auroc", "flagged_wrong", "flagged_correct"]].mean()
r11 = q("g11").groupby(["source", "target", "model"]).macro_f1.mean().unstack()
gain = lambda a, b, ref: f"{r11.loc[(a, b), 'candidate'] - r11.loc[(a, b), ref]:+.3f}".replace("-", "−")
yes = lambda g: "Met" if passed[g] else "Not met"
t_rev = table("TABLE IX<br>Revised claims, tested once on unscored flows", ["Revised claim", "Result", "Measured"], [
    ["G1: 500 target labels suffice", yes("G1"), f"{int((r1.fpr <= .05).sum())} of 12 runs"], ["G2: learned error score", yes("G2"), f"Better in {int(r2.better.sum())} of 48"],
    ["G5: entropy flags errors", yes("G5"), f"AUROC ≥ {r5.auroc.min():.3f}"], ["G6: fewer explanations", yes("G6"), f"≥ {pc(r6.time_saved.min())} time saved"],
    ["G8: features from 100 labels", yes("G8"), f"{int(r8.passed.sum())} of 12 runs"], ["G10: retrain on alarm", yes("G10"), "3 of 4 cases"], ["G11: loss over two networks", yes("G11"), "All limits"]])
met = lambda k: f"{int(v[v.gap == k].passed.sum())} of {int((v.gap == k).sum())}"
t_gap = table("TABLE VIII<br>Status of the eleven gaps", ["Gap", "First result", "Current", "Basis of first result"], [
    ["G1 Cross-dataset", "Unsupported", "Open", "No variant passes with 100 labels"], ["G2 Risk fusion", "Unsupported", "Narrower", "Better in 9, worse in 15 of 24 runs"], ["G3 Abstention", "Verified", "Filled", "No accepted run breaks a limit"],
    ["G4 Sensor errors", "Verified", "Filled", "Joint-loss network only"], ["G5 Explanations", "Unsupported", "Narrower", f"{met('G5')} limits met"], ["G6 Explanation cost", "Partial", "Narrower", "Within a dataset only"],
    ["G7 Leakage", "Verified", "Filled", "No shared flow group"], ["G8 Features", "Partial", "Open", "Feature choice used target labels"], ["G9 Robustness", "Verified", "Filled", f"{met('G9')} limits met, within a dataset"],
    ["G10 Drift", "Partial", "Weak pass", "Limit missed when fixed first"], ["G11 Joint loss", "Unsupported", "Narrower", f"{met('G11')} limits met"]])
t_gap += '<p class="note" style="text-indent:0">First result: outcome for the claim as first defined. Current: status after all later tests (Table XI). Narrower = filled for a narrower claim only, chosen after earlier results. Weak pass = met on IoT-23, where never retraining met it too.</p>'

t_ext = table("TABLE X<br>One-time tests on other networks. Runs passed without/with near copies", ["Gap", "NIDD", "IoT-23", "ToN", "HIKARI"], [
    ["G1", "0, 0 of 12", "0, 0 of 6", "–", "fail*"], ["G2", "10, 12 of 12†", "–", "–", "–"], ["G5", "–", "0, 3 of 6", "–", "–"],
    ["G6", "–", "0, 6 of 6", "5, 6 of 6", "–"], ["G8", "0, 0 of 12", "5, 11 of 12", "10, 10 of 12", "5, 6 of 12"],
    ["G10", "–", "pass‡", "fail", "–"], ["G11", "–", "0, 0 of 6", "–", "–"]])
t_ext += '<p class="note" style="text-indent:0">NIDD = 5G-NIDD, ToN = ToN-IoT, HIKARI = HIKARI-2021. *Mean recall 0.20 and 0.19. †Passed. ‡No benefit over never retraining.</p>'

# exploratory study on flows rebuilt from raw captures (scripts/g1g8_v2)
XP = json.loads((ROOT / "results/g1g8_v2/pilot_result.json").read_text())
XC = json.loads((ROOT / "results/g1g8_v2/cic_friday_result.json").read_text())
xr = pd.read_csv(ROOT / "results/g1g8_v2/explore_runs.csv")
xr = xr[~xr.run.str.endswith("within")].assign(met=lambda r: (r.recall >= 0.8) & (r.false_alarm <= 0.05))
xm = xr.groupby(["source", "run"])[["recall", "false_alarm"]].mean()
t_raw = table("TABLE XII<br>Exploratory: attacks caught / false alarms on flows rebuilt from raw captures", ["Setup", "C→U", "U→C", "Met"], [
    [name, *[f"{100 * xm.loc[(src, run), 'recall']:.0f}% / {100 * xm.loc[(src, run), 'false_alarm']:.1f}%" for src in ("cic", "unsw")],
     f"{int(xr[xr.run == run].met.sum())}/12"] for run, name in (
        ("old_0", "13 features, no labels"), ("new_0", "All, no labels"), ("old_500", "13 features, 500"),
        ("new_500", "All, 500"), ("stable_500", "Stable, 500"), ("anomaly_500", "All + anomaly, 500"))])
t_raw += ('<p class="note" style="text-indent:0">Means of six seeds. "All" adds packet-size, timing, TCP-flag and host-activity features. '
          '"Met" counts runs with recall of at least 80% and at most 5% false alarms.</p>')
xf = xr.pivot_table(index=["source", "seed"], columns="run", values="macro_f1")
x8 = xf.stable_500 - xf.new_500

s2 = pd.read_csv(ROOT / "results/g1g8_v2/step2_runs.csv").assign(met=lambda r: (r.recall >= 0.8) & (r.false_alarm <= 0.05))
s2n = s2.groupby("run").met.sum()

# time-ordered campaign (research/g1_g8_v2): labels only from flows already finished
TC = ROOT / "results/g1g8_v2/recovery_c1"
c1 = pd.read_csv(TC / "g1_by_run.csv")
c1n = c1.groupby("arm").passed.sum()
c1a = c1[c1.arm == "A3_10x50_cautious"]
c1u = c1a[c1a.run.str.startswith("unsw>cic")]
c1copies = int(c1a[c1a.run.str.startswith("cic>unsw")].passed_without_copies.sum())
c8 = pd.read_csv(TC / "g8_by_run.csv")
c8best = int(c8.groupby("arm").passed.sum().max())

# domain adaptation, combined loss and label-free feature choice (research/phase2_5); reproducibility audit (research/phase1_audit)
PM = pd.read_csv(ROOT / "results/phase2_5/marks_networks.csv").set_index(["labels", "arm"])
PS = pd.read_csv(ROOT / "results/phase2_5/summary_networks.csv").set_index(["labels", "source", "arm"])
PF = pd.read_csv(ROOT / "results/phase2_5/marks_features.csv").set_index("selector")
PA = pd.read_csv(ROOT / "results/phase2_5/feature_sets.csv").query("selector == 'all'").groupby("source").macro_f1.mean()
rnd = PF[PF.index.str.startswith("random")]
chosen_sets = PF[~PF.index.str.startswith("random")]
m3 = lambda k, s, a, v="macro_f1": f"{PS.loc[(k, s, a), v]:.3f}"
RA = ROOT / "results/phase1_audit"
AD, AR, AS = (pd.read_csv(RA / f"{n}.csv") for n in ("dataset_audit", "refit", "search_check"))
used = AD.groupby("dataset").final_rows_used_by_any_seed.first()
assert (pd.read_csv(RA / "refit_one_thread.csv").filter(like="changed") == 0).all().all()
assert (AR[~AR.model.isin(["xgboost", "logistic_regression"])].filter(like="changed") == 0).all().all()
longer = (AS.caught_24 - AS.caught_240).groupby(AS.source).max()
t_da = table("TABLE XIII<br>Domain adaptation on development flows. Mean macro-F1 over six seeds, CIC to UNSW / UNSW to CIC", ["Network", "No labels", "500 labels", "Runs passed"], [
    [n, f"{m3(0, 'cic', a)} / {m3(0, 'unsw', a)}" if a != "target_only" else "–", f"{m3(500, 'cic', a)} / {m3(500, 'unsw', a)}",
     "–" if a in ("plain", "target_only") else f"{PM.loc[(0, a), 'phase2_runs']}, {PM.loc[(500, a), 'phase2_runs']}"]
    for n, a in (("Plain", "plain"), ("500 labels only", "target_only"), ("Own scaling", "own_scaling"), ("CORAL", "coral"), ("MMD", "mmd"), ("DANN", "dann"),
                 ("Adversarial", "adversarial"), ("DANN + adv.", "dann_adversarial"), ("Full loss", "full"))])
t_da += '<p class="note" style="text-indent:0">Runs passed: of 12, without labels, then with 500 labels.</p>'

# G5 and G6 with labels of the new network (research/g5_g6_v2), and what a fixed budget can cover at most
N5, N6 = (pd.read_csv(ROOT / f"results/g5_g6_v2/{n}_runs.csv") for n in ("g5", "g6"))
assert len(N5) == len(N6) == 24
way = lambda t, s: t[t.direction == s]
late = N6[N6.time_saved < 0.5]
CAMP = ROOT / "results/final_gap_campaign"
I6, T6 = (pd.read_csv(CAMP / f"{n}_score_20261227/G6_RUNS.csv").query("test_set == 'near_copies_removed'").set_index("seed") for n in ("iot23", "toniot"))
i_wrong = I6.errors / json.loads((CAMP / "iot23_score_20261227/SPLIT_AUDIT.json").read_text())["test"]
t_wrong = T6.errors / T6.flows
share = lambda n: pd.read_csv(CAMP / f"{n}_score_20261227/G6_TIMING.csv").query("mode == 'triggered'").explained.unique().item() / 2000
i_most, t_most = share("iot23") / i_wrong, share("toniot") / t_wrong
assert list(T6.index[~T6.passed]) == [101]
t_new = table("TABLE XIV<br>G5 and G6 on a new network with 1,000 labelled flows. Runs that met each limit", ["Limit", "C→U", "U→C", "All"], [
    [n, *[f"{int(x[x.direction == s].ok.sum())}/12" for s in ("CIC_to_UNSW", "UNSW_to_CIC")], f"{int(x.ok.sum())}/24"] for n, x in (
        ("G5: AUROC ≥ 0.80", N5.assign(ok=N5.auroc >= 0.8)), ("G5: ≥ 80% of wrong flagged", N5.assign(ok=N5.wrong_flagged >= 0.8)),
        ("G5: ≤ 20% of correct flagged", N5.assign(ok=N5.correct_flagged <= 0.2)), ("<b>G5: all three</b>", N5.assign(ok=N5.passed)),
        ("G6: ≥ 80% of errors explained", N6.assign(ok=N6.errors_explained >= 0.8)), ("G6: ≥ 50% of time saved", N6.assign(ok=N6.time_saved >= 0.5)),
        ("<b>G6: both</b>", N6.assign(ok=N6.passed)))])
t_new += '<p class="note" style="text-indent:0">Six seeds and two detectors per direction. Time saved is the slowest of five repeats.</p>'

# G1 and G8 with five source networks (results/g1g8_v2/c2): stopped before the runs on CIC and UNSW
C2 = pd.read_csv(ROOT / "results/g1g8_v2/c2/choose.csv").groupby(["method", "features", "arm", "target"])[["recall", "fpr", "macro_f1"]].mean()
C2_CHOICE = json.loads((ROOT / "results/g1g8_v2/c2/choice.json").read_text(encoding="utf-8"))
C2_NAMES = {"nidd": "5G-NIDD", "iot23": "IoT-23", "toniot": "ToN-IoT", "hikari": "HIKARI-2021"}
c2 = lambda what, target, method="M1", features="all", arm="labelled": C2.loc[(method, features, arm, target), what]
c2_met = lambda m: [n for n in C2_NAMES if c2("recall", n, m) >= 0.8 and c2("fpr", n, m) <= 0.05]
c2_gain = pd.Series({(m, n): c2("macro_f1", n, m, "chosen") - c2("macro_f1", n, m) for m in ("M1", "M2", "M3") for n in C2_NAMES})
c2_label_gain = [c2("macro_f1", n) - c2("macro_f1", n, arm="zero") for n in C2_NAMES]
assert C2_CHOICE["method"] == "M1" and not C2_CHOICE["go_on"] and c2_met("M1") == [] and c2_met("M2") == c2_met("M3") == ["toniot"] and c2_gain.max() < 0
t_many = table("TABLE XV<br>Five source networks and 500 labelled flows of the new network. Means of three seeds", ["New network", "Recall", "False alarms", "Macro-F1, all 13", "Macro-F1, chosen"], [
    [name, pc(c2("recall", n)), pc(c2("fpr", n)), f"{c2('macro_f1', n):.3f}", f"{c2('macro_f1', n, features='chosen'):.3f}"] for n, name in C2_NAMES.items()])

# G1 and G8 with richer inputs (results/g1g8_v2/c3): stopped on HIKARI-2021
C3 = pd.read_csv(ROOT / "results/g1g8_v2/c3/choose.csv").groupby(["method", "features", "arm"])[["recall", "fpr", "macro_f1"]].mean()
C3_CHOICE, C3_AGREE, C3_FIRST, C3_LINK = (json.loads((ROOT / f"results/g1g8_v2/c3/{n}.json").read_text(encoding="utf-8")) for n in ("choice", "agreement", "agreement_first", "unsw_link"))
c3 = lambda what, features="all", arm="labelled", method="R2": C3.loc[(method, features, arm), what]
assert C3_CHOICE["method"] == "R2" and not C3_CHOICE["g1_ok"] and not C3_CHOICE["g8_ok"] and (len(C3_AGREE["kept"]), len(C3_FIRST["kept"])) == (8, 4)
c3_best = C3.xs("labelled", level="arm").recall.max()
assert c3_best < 0.8 and all(c3("macro_f1", f, "labels_only", m) > c3("macro_f1", f, "labelled", m) for m in ("R1", "R2") for f in ("all", "chosen", "old13"))
t_rich = table("TABLE XVI<br>Richer inputs with HIKARI-2021 as the new network, 500 labelled flows. Means of three seeds", ["Inputs", "Training", "Recall", "False alarms", "Macro-F1"], [
    [name, how, pc(c3("recall", f, a)), pc(c3("fpr", f, a)), f"{c3('macro_f1', f, a):.3f}"]
    for f, name in (("old13", "Old 13"), ("all", "All 21"), ("chosen", "Chosen 8")) for a, how in (("labelled", "Sources + labels"), ("labels_only", "Labels only"))])

# upper limits with more labels and with inputs from traffic history (advanced_g1_g8, context_g1_g8, label_choice_g1)
result = lambda f: json.loads((ROOT / f).read_text(encoding="utf-8"))
REACH, HIST, PICK = result("advanced_g1_g8/results/step1/verdict.json"), result("context_g1_g8/results/step2/verdict.json"), result("label_choice_g1/results/verdict.json")
ALIKE = pd.DataFrame(result("advanced_g1_g8/results/step1/nidd.json")).equal_input_limit
pick = pd.concat(pd.DataFrame(result(f"label_choice_g1/results/runs_{n}.json")) for n in PICK["networks"]).query("model == 'forest'")
pk = pick.groupby(["network", "way", "view"])[["recall", "recall_new_attackers", "name_tag"]].mean()
pk_low = int((pick[(pick.network == "iot23") & (pick.way == "spread") & (pick["view"] == "plain")].recall < 0.8).sum())
pk_gain = max(pk.loc[(n, "spread", "plain"), "recall"] - pk.loc[(n, "random", "plain"), "recall"] for n in PICK["networks"])
assert REACH["too_low"] == ["nidd", "hikari"] and HIST["too_low"] == ["nidd"] and PICK["passed"] and PICK["weak"] and pk.xs("plain", level="view").recall.min() >= 0.8
t_hist = table("TABLE XVII<br>Upper limits of recall at 5% false alarms, by study and inputs", ["New network", "A: 13", "B: 13 / 25", "C: 13 / 25", "C: 25, spread"], [
    [C2_NAMES[n], pc(REACH["best_recall"][n]), *(["–"] * 3 if n == "hikari" else [
        f"{pc(HIST['networks'][n]['old_inputs'])} / {pc(HIST['networks'][n]['recall'])}", f"{pc(pk.loc[(n, 'random', 'old'), 'recall'])} / {pc(pk.loc[(n, 'random', 'plain'), 'recall'])}",
        pc(pk.loc[(n, "spread", "plain"), "recall"])])] for n in ("toniot", "iot23", "nidd", "hikari")])
t_hist += ('<p class="note" style="text-indent:0">A and B: up to 40,000 labels, better of two tree models, three and six seeds. C: 2,000 labels, random forest, six seeds. '
           'The studies split the flows differently, so compare within a study only.</p>')

# up to 2,000 labels in time order on CIC and UNSW (time_order_g1); arm A decides
TO = {(n, s): result(f"time_order_g1/results/run_{n}_{s}.json") for n in ("cic", "unsw") for s in (11, 22, 42, 101, 202, 303)}


def rates(counts, end=""):
    tp, fp, tn, fn = counts
    return {"recall" + end: tp / (tp + fn), "fpr" + end: fp / (fp + tn), "f1" + end: (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2}


to = pd.DataFrame([dict(net=n, seed=s, arm=a, **rates(x["counts"]), **rates(x["without_copies"], "_clean")) for (n, s), r in TO.items() for a, x in r["arms"].items()])
to["ok"] = (to.recall >= 0.8) & (to.fpr <= 0.05) & (to.f1 > to[["net", "seed"]].merge(to[to.arm == "F"], on=["net", "seed"]).f1.to_numpy())
to_ok, to_mean = to.groupby("arm").ok.sum(), to.groupby(["arm", "net"])[["recall", "fpr", "fpr_clean"]].mean()
to_a, to_wide = to[to.arm == "A"], to.pivot(index=["net", "seed"], columns="arm", values="fpr")
to_new = [sum(TO[k]["arms"]["A"]["type_not_yet"][i] for k in TO if k[0] == "cic") for i in (0, 1)]
to_cic = sum(sum(TO[k]["arms"]["A"]["counts"][i] for i in (0, 3)) for k in TO if k[0] == "cic")
to_labels = [r["arms"]["A"]["labels"] for r in TO.values()]
TO_VERDICT = result("time_order_g1/results/verdict.json")
assert to_ok.drop("F").to_dict() == TO_VERDICT["runs_passed"] and to_ok["A"] == 1 and to_ok["E"] == 12 and TO_VERDICT["host_rule_passes"] == 12
assert to[(to.arm == 'B') & (to.net == 'unsw')].ok.all() and to_mean.loc[('B', 'unsw'), 'fpr'] < to_mean.loc[('A', 'unsw'), 'fpr']
assert ((to_a.recall >= 0.8) & (to_a.fpr > 0.05)).sum() == 11 and (to[(to.arm == "E") & (to.net == "unsw")].fpr_clean > 0.05).all()
span = lambda net, what: f"{100 * to_a[to_a.net == net][what].min():.1f}% to {100 * to_a[to_a.net == net][what].max():.1f}%"
t_time = table("TABLE XVIII<br>Labels in time order. Mean attacks caught / false alarms over six seeds", ["Setup", "CIC", "UNSW", "Passed"], [
    [name, *[f"{pc(to_mean.loc[(a, n), 'recall'])} / {pc(to_mean.loc[(a, n), 'fpr'])}" for n in ("cic", "unsw")], "–" if a == "F" else f"{to_ok[a]}/12"] for a, name in (
        ("A", "<b>Full setup (decides)</b>"), ("B", "13 inputs only"), ("C", "Quarter of the labels"), ("D", "No source networks"), ("E", "Labels, whole period"), ("F", "No target labels"))])
t_time += '<p class="note" style="text-indent:0">Each row changes one part of the full setup.</p>'

t_scope = table("TABLE XI<br>Status of the gaps by the scope of the claim", ["Status", "Gaps"], [
    ["As first defined", "G3, G4, G7, G9"], ["Narrower claim", "G2, G5, G6, G11"], ["Weak pass", "G10"], ["Open", "G1, G8"]])
t_scope += '<p class="note" style="text-indent:0">G3 and G9 hold within a dataset; G4 for the joint-loss network. G2: network model, 5G-NIDD, 500 labels. G5: entropy, not SHAP. G6: within a dataset. G11: 500 target labels. G10: IoT-23 only.</p>'

box = lambda x, y, wd, t1, t2="": (f'<rect x="{x}" y="{y}" width="{wd}" height="34" rx="3" fill="#fff" stroke="#257de0" stroke-width="1"/><text x="{x + wd / 2}" y="{y + (15 if t2 else 21)}" text-anchor="middle">{t1}</text>'
                                   + (f'<text x="{x + wd / 2}" y="{y + 27}" text-anchor="middle" fill="#555">{t2}</text>' if t2 else ""))
arrow = lambda x1, y1, x2, y2: f'<path d="M{x1} {y1}L{x2} {y2}" stroke="#555" stroke-width="1" marker-end="url(#a)"/>'
svg = ('<svg viewBox="0 0 340 178" font-family="Arial" font-size="8.6"><defs><marker id="a" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0L6 3L0 6z" fill="#555"/></marker></defs>'
       + box(2, 4, 96, "Flow records", "6 quantities") + arrow(98, 21, 120, 21) + box(122, 4, 96, "Feature contract", "13 features") + arrow(218, 21, 240, 21) + box(242, 4, 96, "Detector", "2 × 64 units")
       + box(2, 72, 96, "Valid-change search", "24 steps, up to 5×") + arrow(98, 89, 120, 89) + box(122, 72, 96, "Adversarial copies", "attack flows") + arrow(218, 89, 240, 89) + box(242, 72, 96, "Joint loss", "Eq. (1)")
       + arrow(290, 72, 290, 40) + arrow(50, 38, 50, 70)
       + box(242, 140, 96, "Decision", "calibrated threshold") + box(122, 140, 96, "Error flag", "Eq. (4)") + box(2, 140, 96, "SHAP values", "why, not whether")
       + '<path d="M338 21h1.2v136" stroke="#555" fill="none" stroke-width="1"/>' + arrow(242, 157, 220, 157) + arrow(122, 157, 100, 157) + "</svg>")

refs = [
    'R. Sommer and V. Paxson, "Outside the closed world: On using machine learning for network intrusion detection," in <i>Proc. IEEE Symp. Security and Privacy</i>, 2010, pp. 305–316.',
    'M. Cantone, C. Marrocco, and A. Bria, "Machine learning in network intrusion detection: A cross-dataset generalization study," <i>IEEE Access</i>, vol. 12, pp. 144489–144508, 2024, doi: 10.1109/ACCESS.2024.3472907.',
    'S. Layeghy and M. Portmann, "Explainable cross-domain evaluation of ML-based network intrusion detection systems," <i>Comput. Electr. Eng.</i>, vol. 108, Art. no. 108692, 2023.',
    'G. Apruzzese, M. Andreolini, L. Ferretti, M. Marchetti, and M. Colajanni, "Modeling realistic adversarial attacks against network intrusion detection systems," <i>Digit. Threats: Res. Pract.</i>, vol. 3, no. 3, Art. no. 31, 2022.',
    'A. Madry, A. Makelov, L. Schmidt, D. Tsipras, and A. Vladu, "Towards deep learning models resistant to adversarial attacks," in <i>Proc. ICLR</i>, 2018.',
    'D. Krueger <i>et al.</i>, "Out-of-distribution generalization via risk extrapolation (REx)," in <i>Proc. ICML</i>, PMLR 139, 2021, pp. 5815–5826.',
    'A. Kendall, Y. Gal, and R. Cipolla, "Multi-task learning using uncertainty to weigh losses for scene geometry and semantics," in <i>Proc. CVPR</i>, 2018, pp. 7482–7491.',
    'Z. Chen, V. Badrinarayanan, C.-Y. Lee, and A. Rabinovich, "GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks," in <i>Proc. ICML</i>, PMLR 80, 2018, pp. 794–803.',
    'G. Wang, D. Liu, C. Zhang, and T. Hu, "Deep learning-enabled heterogeneous transfer learning for improved network attack detection in internal networks," <i>Appl. Sci.</i>, vol. 13, no. 21, Art. no. 12033, 2023, doi: 10.3390/app132112033.',
    'S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in <i>Proc. NeurIPS</i>, 2017, pp. 4765–4774.',
    'J. Adebayo <i>et al.</i>, "Sanity checks for saliency maps," in <i>Proc. NeurIPS</i>, 2018, pp. 9505–9515.',
    'D. Hendrycks and K. Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural networks," in <i>Proc. ICLR</i>, 2017.',
    'Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in <i>Proc. NeurIPS</i>, 2017, pp. 4878–4887.',
    'F. Masood, S. Masood, A. Rasool Faridi, A. Zoha, A. Khan, and A. H. Shamsan, "Explanation audits reveal silent failures of machine learning models under distribution shift," <i>Discov. Artif. Intell.</i>, vol. 6, Art. no. 890, 2026, doi: 10.1007/s44163-026-02012-6.',
    'A. Tolay, "Beyond detection accuracy: Measuring explanation cost, stability, and utility for resource-aware IoT intrusion detection," 2026, <i>arXiv:2608.10349</i>.',
    'O. Olukola and N. Rahimi, "AMDS: Attack-aware multi-stage defense system for network intrusion detection with two-stage adaptive weight learning," 2026, <i>arXiv:2603.00859</i>.',
    'A. Bifet and R. Gavaldà, "Learning from time-changing data with adaptive windowing," in <i>Proc. SIAM Int. Conf. Data Mining</i>, 2007, pp. 443–448.',
    'D. Arp <i>et al.</i>, "Dos and don\'ts of machine learning in computer security," in <i>Proc. USENIX Security</i>, 2022, pp. 3971–3988.',
    'I. Sharafaldin, A. Habibi Lashkari, and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," in <i>Proc. ICISSP</i>, 2018, pp. 108–116.',
    'N. Moustafa and J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems," in <i>Proc. MilCIS</i>, 2015, pp. 1–6.',
    'G. Ke <i>et al.</i>, "LightGBM: A highly efficient gradient boosting decision tree," in <i>Proc. NeurIPS</i>, 2017, pp. 3146–3154.',
    'Y. Siriwardhana <i>et al.</i>, "Descriptor: 5G wireless network intrusion detection dataset (5G-NIDD)," <i>IEEE Data Descriptions</i>, vol. 2, pp. 358–369, 2025, doi: 10.1109/IEEEDATA.2025.3592888.',
    'S. Garcia, A. Parmisano, and M. J. Erquiaga, "IoT-23: A labeled dataset with malicious and benign IoT network traffic," version 1.0.0, Zenodo, 2020, doi: 10.5281/zenodo.4743746.',
    'N. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets," <i>Sustain. Cities Soc.</i>, vol. 72, Art. no. 102994, 2021, doi: 10.1016/j.scs.2021.102994.',
    'A. Ferriyan, A. H. Thamrin, K. Takeda, and J. Murai, "Generating network intrusion detection dataset based on real and encrypted synthetic attack traffic," <i>Appl. Sci.</i>, vol. 11, no. 17, Art. no. 7868, 2021, doi: 10.3390/app11177868.',
    'Z. Aouini and A. Pekar, "NFStream: A flexible network data analysis framework," <i>Comput. Netw.</i>, vol. 204, Art. no. 108719, 2022, doi: 10.1016/j.comnet.2021.108719.',
    'Y. Ganin <i>et al.</i>, "Domain-adversarial training of neural networks," <i>J. Mach. Learn. Res.</i>, vol. 17, no. 59, pp. 1–35, 2016.',
    'B. Sun and K. Saenko, "Deep CORAL: Correlation alignment for deep domain adaptation," in <i>Proc. ECCV Workshops</i>, LNCS 9915, 2016, pp. 443–450.',
    'A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf, and A. Smola, "A kernel two-sample test," <i>J. Mach. Learn. Res.</i>, vol. 13, no. 25, pp. 723–773, 2012.',
    'W. Lee and S. J. Stolfo, "A framework for constructing features and models for intrusion detection systems," <i>ACM Trans. Inf. Syst. Secur.</i>, vol. 3, no. 4, pp. 227–261, 2000, doi: 10.1145/382912.382914.',
    'G. Engelen, V. Rimmer, and W. Joosen, "Troubleshooting an intrusion detection dataset: The CICIDS2017 case study," in <i>Proc. IEEE Security and Privacy Workshops</i>, 2021, pp. 7–12.']

A, W = "adv_atk_pair", "within_long"
DRIFT = dr[(dr.dataset == "cic") & (dr.model == "lightgbm")].set_index("strategy").macro_f1.to_dict()
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Provisional manuscript</title><style>
@page {{ size: 8.5in 11in; margin: .75in .62in 1in; }}
body {{ font: 10pt/1.17 "Times New Roman", serif; margin: 0; color: #000; }}
h1 {{ font-size: 21pt; font-weight: normal; text-align: center; margin: 0 0 8pt; line-height: 1.12; }}
.au {{ text-align: center; margin: 0 0 4pt; }} .note {{ text-align: center; font-size: 8.5pt; font-style: italic; margin: 0 0 10pt; }}
.cols {{ column-count: 2; column-gap: .25in; text-align: justify; hyphens: auto; }}
p {{ margin: 0; text-indent: 1.2em; }} p.n {{ text-indent: 0; }} .abs {{ font-weight: bold; font-size: 9pt; text-indent: 0; margin-bottom: 5pt; }}
h2 {{ font-size: 10pt; font-weight: normal; font-variant: small-caps; text-align: center; margin: 9pt 0 4pt; break-after: avoid; }}
h3 {{ font-size: 10pt; font-weight: normal; font-style: italic; margin: 6pt 0 2pt; break-after: avoid; text-align: left; }}
.eq {{ display: flex; justify-content: space-between; margin: 5pt 0; text-indent: 0; }} .eq span:first-child {{ flex: 1; text-align: center; }}
table {{ width: 100%; border-collapse: collapse; font-size: 8pt; margin: 7pt 0; break-inside: avoid; text-align: left; line-height: 1.12; }}
caption {{ font-size: 8pt; margin-bottom: 3pt; text-align: center; }} th {{ border-top: 1px solid #000; border-bottom: .6px solid #000; font-weight: normal; font-style: italic; padding: 1.5pt 2pt; }}
td {{ padding: 1.1pt 2pt; }} th:not(:first-child), td:not(:first-child) {{ white-space: nowrap; }} tr:last-child td {{ border-bottom: 1px solid #000; }}
figure {{ margin: 7pt 0; break-inside: avoid; }} figure img, figure svg {{ width: 100%; display: block; }} figcaption {{ font-size: 8pt; text-align: left; margin-top: 3pt; }}
.wide {{ column-span: all; margin: 8pt 0; }} .wide img {{ width: 86%; margin: 0 auto; }} .refs p {{ font-size: 8pt; text-indent: -1.6em; padding-left: 1.6em; margin-bottom: 1.5pt; line-height: 1.12; }}
</style></head><body>
<h1>Trustworthy Network Intrusion Detection Within and Across Networks: Robustness, Abstention, Explanations and Drift</h1>
<p class="au" style="text-indent:0">[Author One], [Author Two], [Author Three]<br><i>[Department], [College], [City, Country]</i><br>[email placeholders]</p>
<p class="note" style="text-indent:0">Draft manuscript. Authors and venue are to be added. The two-dataset claims are limited to CIC-IDS2017 and UNSW-NB15; Section VI-J reports later tests on four other networks.</p>
<div class="cols">
<p class="abs"><i>Abstract</i>—Learned intrusion detectors are often described as robust, explainable and able to generalize. We test these claims on CIC-IDS2017 and UNSW-NB15. Pass limits, models and thresholds were fixed first, and a set-aside part of the data was then opened once. Adversarial training with a search over valid traffic changes keeps {pc(after[A, 'E01'])} of attacks detected on CIC and {pc(after[A, 'E02'])} on UNSW after the strongest tested attack, against {pc(after['net_full', 'E01'])} and {pc(after['net_full', 'E02'])} for an earlier joint loss, and clean macro-F1 rises as well. Two other claims fail. The strength of a SHAP explanation does not tell us whether a decision is wrong: its AUROC ranges from {au('E04', 'net_full', 'strength')} to {au('E02', 'lightgbm', 'strength')}, while prediction entropy reaches at least {au('E01', 'net_full', 'entropy')} within each dataset. No tested weighting of the joint loss improves both cross-dataset directions while keeping accuracy within each dataset. In a second pre-declared test on unscored flows, three of seven revised claims hold, among them entropy as the error flag and a joint loss that uses 500 labelled flows of the new network. Within each dataset, a simple tree model with monotone limits is as robust as the network. No model transfers well enough without labels from the new network. In later one-time tests on four other networks, two of fourteen gap tests passed, one without any benefit. In a last development study, counts of recent traffic raised recall on CIC from {100 * to_mean.loc[("B", "cic"), "recall"]:.0f}% to over 99%, but with up to 2,000 labels arriving in time order false alarms exceeded 5% in 11 of 12 runs.</p>
<p class="abs"><i>Index Terms</i>—intrusion detection, adversarial training, explainability, cross-dataset generalization, reproducibility</p>

<h2>I. Introduction</h2>
<p class="n">A network intrusion detector is only useful if it works on traffic it has never seen. A good score on one dataset says little about that [1], and studies that move between datasets report large losses [2], [3]. A deployed detector also faces attackers who change their traffic, and the analyst reading its alerts needs to know when a decision may be wrong.</p>
<p>Papers often claim several of these properties for one system without stating any result that would have counted as failure. We did the reverse: we wrote the pass limits first, froze every model and threshold, and only then tested, once, on set-aside data. This paper reports what passed and what did not.</p>
<p>Our contributions are:</p>
<p>1) An adversarial training method for flow data that searches only changes a sender can make, with an evaluation on two datasets, four change sizes and a denser attack not used in training.</p>
<p>2) A test of whether explanation strength reveals wrong decisions, compared with seven other signals. It does not.</p>
<p>3) A controlled study that separates the effect of loss weighting from that of longer training. Within a dataset, the gain comes from the longer training.</p>
<p>4) An audit of eleven research gaps, including two results that we first judged too favourably and later corrected.</p>
<p>5) A study of labels that arrive in time order on a new network. It shows that a detector can pass with labels from the whole period and still fail when they arrive over time.</p>

<h2>II. Related Work</h2>
<p class="n"><i>Generalization.</i> Cantone <i>et al.</i> found cross-dataset accuracy close to chance for most pairs of attacks and datasets [2]. Layeghy and Portmann combined cross-domain tests with explanations [3]. We test generalization, robustness and explanations on the same models.</p>
<p><i>Adversarial traffic.</i> Apruzzese <i>et al.</i> show that many published attacks assume more than a real attacker can do [4]. We take the same view: our attacker sees at most a score and can only add or delay traffic. Adversarial training solves an inner search for the worst input [5]. We replace its gradient step by a search over valid flows.</p>
<p><i>Loss design.</i> Risk extrapolation penalizes differences in loss between environments [6]. Loss weights can be learned from uncertainty [7] or from gradient norms [8]. We compare both with fixed weights. Wang <i>et al.</i> train on a few labelled and many unlabelled flows of the new network, align the two domains by the distance between their distributions, and report better detection across NSL-KDD, UNSW-NB15 and CIC-IDS2017 [9]. We also ask how much of such a gain comes from the labels alone.</p>
<p><i>Explanations and errors.</i> SHAP assigns each feature a share of the score [10]. Explanations need sanity checks [11]. The largest class probability is a strong baseline for finding wrong decisions [12] and supports selective prediction [13]. For tabular models under distribution shift, Masood <i>et al.</i> report that confidence ranks wrong decisions better than the volatility of explanations does, with a mean AUROC of 0.866 against 0.575 [14]. We test another signal, the strength of the explanation, on network flows and with limits set in advance.</p>
<p><i>Cost and fused signals.</i> Tolay explains every alert and those normal decisions whose attack score passes a threshold. On a balanced IoT test set this saves 28% to 32% of the explanation work and covers about 90% of the missed attacks [15]. We explain a fixed share of the flows, count false alarms as well as missed attacks, measure the time saved, and repeat the test on other networks. Olukola and Rahimi combine ensemble disagreement, entropy and an anomaly score with learned weights to detect adversarial traffic [16]. Our test of fused signals (G2) asks instead whether they rank wrong decisions better than a single signal.</p>
<p><i>Drift and evaluation.</i> ADWIN detects changes in a stream [17]. Arp <i>et al.</i> list common errors such as leakage and unsuitable baselines [18].</p>

<h2>III. Research Gaps</h2>
<p class="n">The project tracks eleven gaps, listed in Table VIII. Our main study targets three of them, and later sections report further tests on others. <b>G5:</b> can explanation strength flag wrong decisions? <b>G9:</b> does the detector keep at least 70% of attacks after the strongest tested change? <b>G11:</b> does a weighted joint loss improve transfer in both directions at little cost within a dataset?</p>

<h2>IV. Method</h2>
<h3>A. Features and valid changes</h3>
<p class="n">A flow is described by duration, forward and backward packets, forward and backward IP bytes, and whether it uses UDP. Thirteen features with one definition for both datasets are calculated from these values. The sender may slow a flow, add forward packets and pad them. For a flow <i>x</i> and size <i>s</i>, the valid set <i>V<sub>s</sub></i>(<i>x</i>) holds all flows whose duration and forward packets grow by at most a factor <i>s</i> (plus a fixed allowance of a few hundredths of a second and one packet), whose packets are not padded above 1,500 bytes or their original size, and whose responder values are unchanged. Every changed flow is checked against this set.</p>
<figure>{svg}<figcaption>Fig. 1. Architecture. The search for adversarial copies uses the current detector and is repeated in every epoch.</figcaption></figure>
<h3>B. Joint loss</h3>
<p class="n">The detector <i>f</i> has two hidden layers of 64 units. It minimizes</p>
<div class="eq"><span><i>L</i> = <i>w</i><i>L</i><sub>cls</sub> + <i>αL</i><sub>gen</sub> + <i>βL</i><sub>rob</sub> + <i>γL</i><sub>exp</sub>.</span><span>(1)</span></div>
<p class="n"><i>L</i><sub>cls</sub> is class-weighted cross-entropy ℓ. <i>L</i><sub>gen</sub> is the variance of <i>L</i><sub>cls</sub> over three groups of source attack families and normal time blocks. <i>L</i><sub>rob</sub> is the cross-entropy on changed flows. <i>L</i><sub>exp</sub> is one minus the cosine similarity between the gradient-times-input explanations of a flow and its changed copy.</p>
<h3>C. Adversarial training</h3>
<p class="n">The earlier joint loss used random valid changes. We replace them with</p>
<div class="eq"><span><i>x</i>* ≈ argmin<sub><i>x</i>′ ∈ <i>V<sub>s</sub></i>(<i>x</i>)</sub> <i>f</i>(<i>x</i>′),</span><span>(2)</span></div>
<p class="n">for attack flows, found by a 24-step search. Normal flows stay unchanged. The size <i>s</i> grows from 1.5 to 5 over the first half of training. The robustness term becomes</p>
<div class="eq"><span><i>L</i><sub>rob</sub> = ℓ(<i>f</i>(<i>x</i>*), <i>y</i>) + <i>λ</i>(<i>f</i>(<i>x</i>) − <i>f</i>(<i>x</i>*))²,</span><span>(3)</span></div>
<p class="n">with <i>λ</i> = 0.1. In every second epoch the clean flows also carry sensor errors of up to 5% in time and 5% lost packets. The selected setting uses <i>w</i> = <i>β</i> = 1, <i>α</i> = <i>γ</i> = 0 and 30 epochs.</p>
<h3>D. Loss weighting</h3>
<p class="n">We compare fixed weights (1, 1, 1, 0.2), four times more class loss, four times more generalization loss, uncertainty weights [7], gradient-norm balancing [8], removal of each extra term, and more class loss with 30 epochs.</p>
<h3>E. Error flag</h3>
<p class="n">With SHAP values <i>φ<sub>j</sub></i>(<i>x</i>) of the score, explanation strength is <i>S</i>(<i>x</i>) = Σ<sub><i>j</i></sub> |<i>φ<sub>j</sub></i>(<i>x</i>)|. A decision is flagged when</p>
<div class="eq"><span><i>σS</i>(<i>x</i>) &gt; <i>τ</i>, <i>σ</i> ∈ {{−1, +1}}.</span><span>(4)</span></div>
<p class="n">Development flows set the direction <i>σ</i> and the threshold <i>τ</i>, which flags 18% of correct decisions there. The same rule is applied to seven other signals, among them entropy, distance to training flows and disagreement with two other models.</p>

<h2>V. Experimental Setup</h2>
<p class="n"><i>Data.</i> CIC-IDS2017 [19] and UNSW-NB15 [20] hold 2,114,796 and 1,653,775 flows after keeping TCP and UDP and at most 20 copies of an identical flow. Flows with the same signature form a group. About 20% of the groups of each dataset were set aside, and their labels were masked during development. The other groups are split 60/20/20 into training, validation and development parts, and no group crosses a split. Each run uses 40,000 training and 40,000 final flows.</p>
<p><i>Protocol.</i> Limits, candidates and selection rules were committed before the first run. Nine adversarial and nine loss settings were trained on three seeds and compared on development flows only. The selected settings were trained on six seeds, three of them new. Models and thresholds were hashed, and the set-aside labels were opened once.</p>
<p><i>Limits.</i> G5: at least 80% of wrong and at most 20% of correct decisions flagged, and AUROC of at least 0.80, for LightGBM [21] and the network in all four directions. G9: recall of at least 70% after the attack and at most 0.01 loss of macro-F1, on both datasets. G11: a gain of at least 0.01 in both cross-dataset directions and a loss of at most 0.01 within each dataset.</p>
<p><i>Attack.</i> Score-guided and decision-only searches use up to 200 queries on 300 attack flows per run. We report the lower recall of the two. A flow counts as caught only if it is caught before and after the change.</p>
<p><i>Controls.</i> The selected settings train for 30 epochs and the references for 12. Before the final test we therefore added 30-epoch versions of both references.</p>

<h2>VI. Results</h2>
<h3>A. Clean detection</h3>
{t_clean}
<p class="n">Tree ensembles are best within a dataset (Table I). From CIC to UNSW they catch almost no attacks. The best network reaches a macro-F1 of {f1(W, 'E03')} there and catches {pc(c.loc[(W, 'E03'), 'attack_recall'])} of attacks, which is not enough for use.</p>
<h3>B. Robustness (G9)</h3>
{t_dev}
<p class="n">Table II shows how we chose the setting. The rule took the highest recall on the weaker dataset among settings that lost at most 0.01 macro-F1. Searching for the hardest change helps most on UNSW. Leaving normal flows alone helps further. An attacker has no reason to change normal traffic, so changing it only makes the task harder.</p>
{t_rob}
<figure><img src="../results/xids/final/figures/g9_strength.png" alt="Attacks still caught by size of the allowed change"><figcaption>Fig. 2. Attacks still caught, by size of the change. Lines are means and bands the range of six seeds. The dashed line is the 70% limit. Training used changes of up to 5×.</figcaption></figure>
<p class="n">All G9 limits are met in every seed (Table III, Fig. 2). Compared with the joint loss, recall after the attack rises by {100 * (after[A, 'E01'] - after['net_full', 'E01']):.1f} points on CIC and {100 * (after[A, 'E02'] - after['net_full', 'E02']):.1f} points on UNSW, and macro-F1 by {d(A, 'net_full', 'E01')} and {d(A, 'net_full', 'E02')}. Longer training explains the higher macro-F1, since the 30-epoch joint loss reaches {f1('net_full_long', 'E01')} and {f1('net_full_long', 'E02')}. It does not explain the robustness, where that control keeps only {pc(after['net_full_long', 'E02'])} on UNSW.</p>
<p>One concern is that the test attack resembles the training search. We therefore also tried a grid of 1,000 valid changes per flow after the final test. Mean recall stays at {pc(grid.loc[(A, 'E01'), 'mean'])} and {pc(grid.loc[(A, 'E02'), 'mean'])}. The lowest single run is {pc(grid.loc[(A, 'E02'), 'min'])} on UNSW, just below 70%.</p>
<p>LightGBM limited to scores that cannot fall when the sender adds time, packets or bytes keeps {pc(after['monotone_lgbm', 'E01'])} and {pc(after['monotone_lgbm', 'E02'])} with better clean results within each dataset. Its weakness is sensor error, which changes {pc(c.loc[('monotone_lgbm', 'E01'), 'changed_by_sensor_error'])} of its CIC decisions, against {pc(c.loc[(A, 'E01'), 'changed_by_sensor_error'])} for the network.</p>
<h3>C. Explanations and errors (G5)</h3>
{t_err}
<p class="n">Only {met('G5')} limits are met, and all three only for LightGBM within UNSW (Table IV, Fig. 3). The useful direction differs between detectors and datasets, and the scale moves between networks: the frozen threshold flags {pc(g.loc[('E04', 'lightgbm', 'strength'), 'flagged_correct'])} of correct LightGBM decisions from UNSW to CIC. The reason is that strength measures how hard the features push in total, not how close the call is.</p>
<p>Entropy meets all three limits for both detectors within each dataset, and in no cross-dataset case. Entropy was only a comparison signal in this test, so the finding needs its own confirmation. Even so, most of its flags are false alarms, because errors are rare within a dataset.</p>
<figure class="wide"><img src="../results/xids/final/figures/g5_roc.png" alt="ROC curves for detecting wrong decisions"><figcaption>Fig. 3. ROC curves for detecting wrong decisions, mean of six seeds. A useful flag must pass through the dashed box at the upper left. The direction of each signal was fixed on development flows, so a curve can fall below the diagonal.</figcaption></figure>
<h3>D. Loss weighting and ablation (G11)</h3>
{t_loss}
<p class="n">The rule selected more class loss with 30 epochs. It gains {d(W, 'net_base', 'E03')} from CIC to UNSW and loses {-p.loc[(W, 'net_base', 'E04'), 'difference']:.3f} in the other direction, so G11 fails (Table V). None of the other settings meets all four limits either.</p>
<p>The plain network with 30 epochs shows the same pattern. Against it, the selected loss changes macro-F1 by {d(W, 'net_base_long', 'E01')} and {d(W, 'net_base_long', 'E02')} within the datasets. The gain there comes from longer training. Longer training also fits the source more closely, and 8 of the 13 features point toward attack in one dataset and toward normal in the other. Source validation could not show this: the selected setting had the best held-out score on UNSW and the lowest result of all loss settings on CIC.</p>
{t_grad}
<p class="n">Table VI shows the gradients of each term with fixed weights. The generalization term has by far the smallest gradient. Its environments are parts of one network, which may be too similar to teach the model about another. The robustness gradient mostly agrees with the class gradient, while the explanation gradient opposes it on UNSW. Balancing the norms did not help: it raises the weight of a term that carries little information about the other network.</p>
<figure><img src="../results/xids/final/figures/g11_convergence.png" alt="Class loss by epoch"><figcaption>Fig. 4. Class loss during training, mean of three seeds. At epoch 12 the loss is still falling, so the 12-epoch references are not fully trained.</figcaption></figure>
<p>Fig. 4 shows why these controls matter. After 12 epochs training has not converged, and a comparison of settings with different training length mixes two effects.</p>
<h3>E. Cost</h3>
{t_cost}
<p class="n">Adversarial training takes {sec['adv_atk_pair'] / sec['net_full']:.1f} times as long as the 12-epoch joint loss and {sec['adv_atk_pair'] / sec['net_full_long']:.1f} times as long as the 30-epoch one (Table VII). It adds nothing to prediction time. Entropy comes with the prediction, while SHAP values cost milliseconds per flow. As an error flag, explanation strength is therefore both weaker and far more expensive. Times were measured with six runs in parallel on eight CPU cores and serve for comparison only.</p>
<h3>F. Statistical analysis</h3>
<p class="n">Within each run we resampled flow groups 300 times. The adversarial network has a clearly higher macro-F1 than the joint loss in {p.loc[(A, 'net_full', 'E01'), 'better']} of 6 runs on CIC and {p.loc[(A, 'net_full', 'E02'), 'better']} of 6 on UNSW. The selected G11 loss is clearly worse than the plain network in {p.loc[(W, 'net_base', 'E04'), 'worse']} of 6 runs from UNSW to CIC. Over seeds we used an exact sign-flip test. With six seeds its smallest p-value is 0.031, and none of the comparisons stays below 0.05 after Holm correction. We therefore rely on effect size and consistency and claim no significance.</p>
<h3>G. All gaps</h3>
{t_gap}
<p class="n">Table VIII covers the whole project. "Verified" means that a limit written before the test was met on these two datasets. The gaps not discussed above come from an earlier locked study with three seeds. Two of them, G2 and G8, had first been marked as filled. We withdrew this because G2 had been compared with a weaker signal than declared, and the features for G8 had been chosen with labels of both datasets.</p>

<p>The earlier study also gives context for the other gaps. <i>Abstention (G3):</i> with an internal target of 7% missed attacks, automatic use is allowed in 10 of 12 within-dataset runs and none breaks the 10% limit. It is refused in every cross-dataset run. The stricter target was added after one run had broken the limit, and was then checked on fresh flows. <i>Drift (G10):</i> retraining raises the macro-F1 of LightGBM on later CIC days from {DRIFT['static']:.3f} to {DRIFT['retrain_always']:.3f}, and retraining only after an alarm reaches {DRIFT['retrain_on_alarm']:.3f}. <i>Explanation cost (G6):</i> explaining only uncertain flows and alerts saves enough time in nearly all within-dataset runs. From UNSW to CIC most flows look uncertain, and the saving is lost. <i>Transfer (G1):</i> 100 labelled target flows raise macro-F1 well above the zero-shot result, but no variant met its limit in all six runs.</p>

<h3>H. Revised claims</h3>
{t_rev}
<p class="n">The final study left 195,207 CIC and 112,107 UNSW set-aside flows in groups that it had not scored. We used samples of them for one more test. New methods were developed on open flows only, and seven revised claims were fixed before the labels were opened (Table IX). They are narrower than the original gaps or differ from them, so they do not replace the results in Table VIII.</p>
<p><i>Entropy (G5)</i> meets all limits within both datasets with the thresholds frozen earlier. It flags at least {pc(r5.flagged_wrong.min())} of wrong and at most {pc(r5.flagged_correct.max())} of correct decisions. <i>Selective explanation (G6)</i> passes in all 24 within-dataset runs. <i>The joint loss (G11)</i> now treats 500 labelled target flows as an environment of their own. Against the 12-epoch plain network it gains {gain('cic', 'unsw', 'net_base')} from CIC to UNSW and {gain('unsw', 'cic', 'net_base')} from UNSW to CIC, with no loss on the source. Most of this comes from the labels: over a control with the same labels the loss adds {gain('cic', 'unsw', 'control')} and {gain('unsw', 'cic', 'control')}. Against a plain network trained equally long, the source macro-F1 changes by {gain('cic', 'cic', 'net_base_long')} on CIC and {gain('unsw', 'unsw', 'net_base_long')} on UNSW.</p>
<p>Four claims were missed. With 500 labels every run catches at least {pc(r1.attack_recall.min())} of attacks, but one run has {100 * r1.fpr.max():.2f}% false alarms, above the 5% limit. The learned error score helps within a dataset and fails from CIC to UNSW. Features chosen with 100 labels help in all six runs from UNSW to CIC, but in only three of six the other way. Retraining on alarm misses its limit for the network on UNSW, where no alarm was raised although retraining would have helped. We did not tune the methods and run these tests again.</p>
<h3>I. Exploratory follow-up</h3>
<p class="n">We then tried new methods for G1, G2, G8 and G10 on development flows only. A part of these flows was kept back and scored once with the chosen settings. No unopened test data is left, so these results confirm nothing and change no status. With 500 flows labelled as they come, G1 meets its limits in {int(rec['g1'].loc['pooled'].runs_passed)} of 12 runs. Without test flows that equal a labelled flow in all but duration, only {int(rec['clean'].sum())} pass. A retraining policy that watches labelled errors meets the G10 limits, but so does retraining on every second window. Fusion with target labels wins {int(rec['g2'].wins)} of 48 runs, short of the 36 needed. Chosen features beat all 13 in every run, yet they catch only {pc(rec['g8'].loc['forward'].recall_E03)} of attacks from CIC to UNSW.</p>

<h3>J. Tests on other networks</h3>
<p class="n">We then tested gaps on four further networks: 5G-NIDD [22], IoT-23 [23], ToN-IoT [24] and HIKARI-2021 [25]. Each test had its own limits and methods, locked with the code before the labels of that network were read, and was scored once. A gap passes only if it passes both with and without test flows that equal a labelled-pool flow in everything but duration. Most of these tests use labelled flows of the new network (Table X).</p>
{t_ext}
<p><i>G2</i> passed on 5G-NIDD: fusing risk signals with 500 target labels ranks the errors of the network better than the signal chosen on the source. The detector being ranked is poor there. <i>G10</i> met its mark on IoT-23, but never retraining met it too. On ToN-IoT, where never retraining fails the mark, the policy also missed it. <i>G6</i> saved 55–57% of the time on IoT-23 and 54–56% on ToN-IoT. It failed on the share of errors explained; Section VI-N gives the reasons. All other tests failed.</p>
<p>The HIKARI-2021 test came last. Its marks for G1 and G8 were easier than before and were chosen after the earlier results were known: an average recall of 80% with at most 5% false alarms, and better features in 9 of 12 runs. Both were missed. The detector raised few false alarms but caught only about one attack in five.</p>
<p>IoT-23 and 5G-NIDD served as sources in later tests, and the studies of Sections VI-O to VI-R used these networks for development. ToN-IoT was not new to this project: an earlier phase had trained and tested on it, although this study had not read its labels and developed no method on it.</p>
<p>Table XI summarizes all gaps by the scope of the claim that passed. The narrower claims were chosen after earlier results were known, so they are weaker evidence than the claims fixed at the start. The first results in Table VIII are unchanged; its column “Current” repeats this summary.</p>
{t_scope}

<h3>K. Exploratory: features from raw captures (G1, G8)</h3>
<p class="n">We then rebuilt flows from raw captures with NFStream [26], using eight UNSW-NB15 captures and the Friday capture of CIC-IDS2017, taken from a third-party mirror because the official host could not be reached. Matching limits were fixed first. UNSW passed: all but {round(XP["events_in_capture_time"] * (1 - XP["matched_event_share"]))} of {XP["events_in_capture_time"]:,} attack events within capture time matched a flow, and {100 * XP["conflicting_flow_share"]:.2f}% of matched flows carried two attack types. CIC failed: {100 * XC["conflicting_flow_share"]:.1f}% of its attack flows also matched a row labelled normal, mostly in the denial-of-service traffic, against a limit of 1%. We left the conflicting and unmatched flows out and went on. These results are therefore exploratory. They fill no gap and cannot be compared with the earlier tables, since the flows differ (Table XII).</p>
{t_raw}
<p>From CIC to UNSW with 500 target labels, the richer features raise recall clearly over the 13 features, but no setup meets the mark in every run. Without target labels none is usable. Keeping only features that point the same way in both networks changes macro-F1 by {f"{x8.mean():+.3f}".replace("-", "−")} on average and gains more than 0.01 in {int((x8 > 0.01).sum())} of 12 runs. The labelled and test flows come from the same capture, which favours the setups with labels.</p>
<p>We then tried four further changes, fixed before running: a threshold aimed at 4% false alarms, a cautious threshold based on the upper confidence bound of the false alarm rate, an added random forest, and labels picked in two rounds. These were chosen after seeing Table XII. The cautious threshold raised the runs meeting the mark from {s2n["baseline"]} to {s2n["w2_cautious"]} of 12, still not all. When the labels came only from the earlier half of each capture and the test flows from the later half, the baseline met it in {s2n["time_baseline"]} runs and the cautious threshold in {s2n["time_combined"]}. The higher numbers therefore depend on labels and test flows coming from the same period.</p>

<h3>L. Time-ordered labels (G1, G8)</h3>
<p class="n">In a further development study we replayed the flows of the target network in time order. A label could be asked only for a flow that had already finished, it arrived one hour later (an assumed delay), each run had at most 500, and no scored flow was ever labelled. With the 13 features, six seeds and both directions, G1 asks for at least 80% of attacks and at most 5% false alarms in every one of 12 runs, with macro-F1 above the detector without target labels. That detector passed {c1n["A0_source_only"]} runs. One early batch of 500 random labels passed {c1n["A1_one_early_batch"]}, ten batches of 50 passed {c1n["A2_10x50"]}, and ten batches with a cautious threshold passed {c1n["A3_10x50_cautious"]}. Two further variants, added after these results, passed {c1n["A4_10x50_source_correction"]} and {c1n["A5_30_per_block_cautious"]}. A reference that draws 500 labels from all time periods, half of them attacks by using the true classes, passed {c1n["O0_registered_balanced_not_causal"]}. It differs in both timing and class balance, so the gap cannot be put down to timing alone. With the cautious threshold every run from UNSW to CIC failed (mean recall {pc(c1u.recall.mean())}). CIC attack types come on different days, so many attacks arrive before any labelled example of their type. Of the six runs from CIC to UNSW that passed, only {c1copies} still passes without test flows that resemble a labelled flow in packets, bytes and protocol. For G8, no subset of the features, chosen or random, gained more than 0.01 in macro-F1 with an interval above zero in more than {c8best} of 12 runs. Both gaps stay open.</p>

<h3>M. Domain adaptation and combined loss (G1, G8, G11)</h3>
<p class="n">We also tested common domain adaptation methods with the 13 features: a domain-adversarial network (DANN) [27], alignment of means and covariances after CORAL [28], a kernel mean discrepancy (MMD) [29], and scaling each network with its own unlabelled flows. We also trained a full loss that joins DANN, adversarial training and a calibration term. Settings and marks were fixed before the run, with a weight of 1 for every added loss. All flows are development flows used before, so the results are exploratory. With labels, 250 of the 500 target labels train the network and 250 set the threshold. A run passes with at least 80% recall, at most 5% false alarms and a higher macro-F1 than the plain network and, with labels, than the target labels alone.</p>
{t_da}
<p>No method passed all 12 runs (Table XIII). Without target labels no run of any method met the recall and false alarm limits. With 500 labels, the labels alone come close to every method. Own scaling is above the plain network in {PM.loc[(500, "own_scaling"), "runs_above_plain"]} of 12 runs, but the mean gain is only {PM.loc[(500, "own_scaling"), "gain_from_cic"]:.3f} and {PM.loc[(500, "own_scaling"), "gain_from_unsw"]:.3f} (p = {PM.loc[(500, "own_scaling"), "p_from_cic"]:.2f} and {PM.loc[(500, "own_scaling"), "p_from_unsw"]:.2f}, not corrected). The full loss missed its mark with and without labels: a gain of at least 0.01 over the plain network in both directions, at most 0.01 lost on the source, and no lower recall after attack. Adversarial training with labels raised recall after attack from {pc(PS.loc[(500, "cic", "plain"), "recall_after_attack"])} to {pc(PS.loc[(500, "cic", "adversarial"), "recall_after_attack"])} from CIC to UNSW and from {pc(PS.loc[(500, "unsw", "plain"), "recall_after_attack"])} to {pc(PS.loc[(500, "unsw", "adversarial"), "recall_after_attack"])} from UNSW to CIC, with almost the same macro-F1.</p>
<p>For G8 we chose six features without target labels by seven criteria: distance between the networks (Jensen–Shannon, population stability index), mutual information, a mix of both kinds, permutation importance, SHAP and stability selection. They were clearly better than all 13 features in {chosen_sets.better.min()} to {chosen_sets.better.max()} of 12 runs, and five random sets in {rnd.better.min()} to {rnd.better.max()}. No criterion is therefore clearly better than chance. All 13 features reach a macro-F1 of only {PA["cic"]:.3f} and {PA["unsw"]:.3f}.</p>

<h3>N. Errors and explanation cost on a new network (G5, G6)</h3>
<p class="n">The narrower claims for G5 and G6 hold within a dataset only. We therefore tested once, on development flows used before, whether 1,000 labelled flows of the new network extend them. Of these, 500 adapt the detector and 500 train a small decision tree that flags wrong decisions. For G5 the tree uses entropy and SHAP signals. For G6 a tree without SHAP signals ranks the flows, and the riskiest 40% are explained. Limits were fixed before the run and had to be met in all 24 runs. The 40% was chosen after earlier results on these datasets were known.</p>
{t_new}
<p>Neither claim held (Table XIV). G5 passed {int(N5.passed.sum())} and G6 passed {int(N6.passed.sum())} of 24 runs. Compared with the same tree without them, the SHAP signals clearly helped in {int((N5.shap_gain_low > 0).sum())} runs and clearly hurt in {int((N5.shap_gain_high < 0).sum())}. Entropy alone had the higher AUROC in {int((N5.auroc_entropy > N5.auroc).sum())} of 24 runs (mean {N5.auroc_entropy.mean():.3f} against {N5.auroc.mean():.3f}), but it was not a separate test with its own limits. In G6, {len(late)} runs missed the time limit, with {pc(late.time_saved.min())} to just under 50% saved in the slowest repeat. Their median repeat saved at least {pc(late.time_saved_median.min())}, so the misses mostly reflect how much the timing varies; in {int((~late.quiet).sum())} of them other programs also kept the computer too busy. A faster SHAP program would not settle this, because it speeds up both sides of the comparison.</p>
<p>A fixed budget also has a ceiling. If a share <i>b</i> of the flows is explained and the detector is wrong on a share <i>e</i>, at most <i>b</i>/<i>e</i> of the errors can be covered, even with a perfect ranking. A budget of 40% cannot reach 80% once more than half of the decisions are wrong. Without near copies, the detectors in the IoT-23 test were wrong on {100 * i_wrong.min():.0f}% to {100 * i_wrong.max():.0f}% of flows. The limit was out of reach in {int((i_most < 0.8).sum())} of 6 runs. In the other {int((i_most >= 0.8).sum())} it was possible, but the ranking was too weak: all 6 runs covered {100 * I6.error_coverage.min():.0f}% to {100 * I6.error_coverage.max():.0f}% of errors. On ToN-IoT the one failed run had {100 * t_wrong[101]:.0f}% wrong decisions, so its budget of {100 * share("toniot"):.0f}% could cover at most {100 * t_most[101]:.0f}%; it covered {pc(T6.error_coverage[101])}. In the 24 runs of Table XIV at most {100 * (N6.errors / 2000).max():.0f}% of decisions were wrong, so the ceiling does not explain those misses. This analysis was made after the results were known.</p>

<h3>O. Many source networks (G1, G8)</h3>
<p class="n">All studies above that aimed at G1 and G8 on CIC-IDS2017 and UNSW-NB15 trained on one source network. We therefore wrote a plan for training on five, with the target always left out, and fixed it before any run. The four networks of Section VI-J, whose one-time tests were finished, were released for training and for choosing the method, so they can no longer serve as independent tests. Each took a turn as the new network, with 500 random labelled flows of it. Three methods were compared: a random forest on the pooled flows, the same with each network scaled by its own unlabelled flows, and the same with an added score for flows unlike normal traffic. The one with the best macro-F1 on its worst network was kept. For G8, a feature was kept if it pointed the same way in at least four of the five sources. The runs on CIC and UNSW were allowed only if at least three of the four networks reached 80% recall with at most 5% false alarms and gained more than 0.01 in macro-F1 from the chosen features.</p>
{t_many}
<p>Neither condition held on any network (Table XV), so the study stopped and the runs on CIC and UNSW were not made. The plain pooled forest was kept. Its false alarms were within the limit on three networks, but recall was too low on all four. The other two methods met both G1 limits on ToN-IoT only, so choosing one of them would not have changed the outcome. The 500 labels raised macro-F1 on every network, by {min(c2_label_gain):.3f} to {max(c2_label_gain):.3f}. The chosen features lowered it on every network and with every method. There was no run with a single source under the same settings, so we cannot say how much the extra networks helped. We also did not test why recall stayed low.</p>

<h3>P. Richer inputs (G1, G8)</h3>
<p class="n">The next study asked whether the 13 features leave out information that transfer needs. A new plan, fixed before any detector of this study was trained, proposed 20 more inputs: packet sizes, times between packets and shares of TCP flags. The three datasets with such data come from different flow programs, so an input was kept only if CICFlowMeter and NFStream agreed on it for {C3_AGREE["paired"]:,} paired flows of CIC Friday, without reading labels. The limits were a rank correlation of at least 0.90 and at least 80% of flows within 10%, 1 ms or 1 byte. Eight inputs passed, exactly the minimum the plan required: five packet sizes and three spreads of the time between packets. All flag shares failed. A first check had kept only four, partly because our code used a wrong header size for UDP. We corrected that error and left the limits unchanged. For UNSW-NB15 the study used the eight raw captures we could read, with {100 * C3_LINK["linked_share"]:.1f}% of their flows linked to the official table.</p>
<p>CIC-IDS2017 and UNSW-NB15 were the sources and HIKARI-2021, already used in earlier tests, was the new network. Two methods were compared: a random forest, and the same with an added score for flows unlike normal traffic, which had the higher macro-F1 and was kept. For G8, an input was kept if it pointed the same way in both sources. The 12 runs on CIC and UNSW were allowed only if HIKARI-2021 met the G1 limits of 80% recall and 5% false alarms and the chosen inputs gained more than 0.01 in macro-F1.</p>
{t_rich}
<p>Both conditions failed (Table XVI), so the runs on CIC and UNSW were not made. Recall was {pc(c3("recall"))} with {pc(c3("fpr"))} false alarms, and the chosen inputs changed macro-F1 by {format(C3_CHOICE["g8_gain"], "+.3f").replace("-", "−")}. No method or input set trained on the sources and the labels caught more than {pc(c3_best)} of attacks. The eight added inputs gave no gain over the old 13. Training on the 500 labels alone scored slightly higher than adding the two sources, with every method and input set. These differences are small and come from three seeds on one network, so we do not read them as real effects. The study covers only the inputs that both programs measure alike; it does not show that timing or flags carry no useful information. HIKARI-2021 was made with a third program, which was not part of the agreement check.</p>

<h3>Q. Traffic history and more labels (G1)</h3>
<p class="n">Three short studies then looked for what limits recall. The rules and code of each were locked before its first training. They used networks from earlier tests, so they are development evidence. Their recall is an upper limit, because the threshold was set on the scored flows themselves (Table XVII).</p>
{t_hist}
<p><i>Study A</i> asked whether the 13 features can reach the mark at all if a network supplies up to 40,000 labelled flows of its own. On 5G-NIDD and HIKARI-2021 they did not, with a random forest or with LightGBM. On 5G-NIDD attacks and normal flows often have the same 13 values, so even the best possible rule on them would catch only about {100 * ALIKE.mean():.0f}% of attacks within the false alarm limit.</p>
<p><i>Study B</i> added 12 inputs that count what the sender, the receiver and the pair did in the last 5 to 30 minutes, for example their flows, the number of different receivers and ports, and the share of flows without a reply. Such counts are an old idea in intrusion detection [30]. Addresses served for counting only and were never inputs. HIKARI-2021 had to be left out because its records hold no start times, so it remains unsolved. Labelled and scored flows were kept apart by host and time. The counts raised recall on IoT-23 and 5G-NIDD, but 5G-NIDD reached only {pc(HIST["networks"]["nidd"]["recall"])} instead of 80%, and the study stopped as its rule required.</p>
<p><i>Study C</i> spread 2,000 labels over groups of similar flows, hosts and times and compared this with a random choice. With the 25 inputs both reached a mean recall of 80% on all three networks, and spreading the labels gained at most {100 * pk_gain:.1f} points. The counts helped here too. With the 13 features alone, 5G-NIDD reached {pc(pk.loc[('nidd', 'random', 'old'), 'recall'])}, more than in studies A and B with far more labels, which suggests that the result depends strongly on how the flows are split. The pass is weak by a rule set in advance: on ToN-IoT, simply remembering which hosts attacked caught {100 * pk.loc[("toniot", "spread", "plain"), "name_tag"]:.0f}% of attacks, and the forest caught only {pc(pk.loc[("toniot", "spread", "plain"), "recall_new_attackers"])} of those from hosts without a labelled attack. On IoT-23, {pk_low} of 6 runs stayed below 80%. The labels came from the whole recording, which a detector in use would not have.</p>

<h3>R. Up to 2,000 labels in time order (G1)</h3>
<p class="n">The last study therefore returned to time order, on CIC-IDS2017 and UNSW-NB15. Flows were replayed by start time. A label could be asked only for a finished flow, it arrived one hour later, each run had at most 2,000, and no scored flow was ever labelled. A random forest with the 25 inputs learned from the arrived labels and from 2,000 flows of each of four other networks. A cautious threshold was set on the arrived normal labels. A variant with an added score for unusual flows was first compared on IoT-23, ToN-IoT and 5G-NIDD and was not clearly better. As in Section VI-L, every one of 12 runs had to meet the limits. With 2,000 labels instead of 500 this is an easier claim. Everything was locked before any label was read for this study, and only the first row of Table XVIII decides.</p>
{t_time}
<p>The mark was missed: {to_ok["A"]} of 12 runs passed. The reason is no longer missed attacks. Recall was above {int(1000 * to_a.recall.min()) / 10}% in every run, but false alarms were {span("cic", "fpr")} on CIC and {span("unsw", "fpr")} on UNSW. On CIC the counts made the difference, since recall with the 13 features alone was {pc(to_mean.loc[("B", "cic"), "recall"])}. There, {100 * to_new[0] / to_cic:.0f}% of the scored attacks were of a type without any label so far, and {pc(to_new[1] / to_new[0])} of these were still caught. On UNSW the counts were not needed: the 13 features alone passed all six runs, with fewer false alarms. A quarter of the labels was not enough. Without the source networks false alarms were lower in {int((to_wide.D < to_wide.A).sum())} of 12 runs, while recall on CIC fell to as low as {pc(to[(to.arm == "D") & (to.net == "cic")].recall.min())}. That row was planned as a comparison, so its {to_ok["D"]} passes are not a result.</p>
<p>With 2,000 random labels from the whole period all 12 runs passed. Unlike the reference of Section VI-L, these labels were drawn without using the classes. This points to the time order of the labels as the main obstacle, but it does not prove it, because labels from the whole period also include flows much like the scored ones. Without test flows that resemble a labelled flow, false alarms on UNSW rise to {pc(to_mean.loc[("E", "unsw"), "fpr_clean"])} in this row, and none of its six runs there stays within the limit.</p>
<p>After the result we looked at where the false alarms arise. They come in bursts. On UNSW, 57% of them fall in one stretch of 75 minutes in which normal traffic grew quickly. On CIC, 31% to 37% are replies of a host to its attacker within five minutes, which the dataset labels as normal. Without these replies three of the six CIC runs would still miss the limit. A pass would also have been weak. A rule that only remembers which hosts attacked, with its best threshold, keeps to the recall and false alarm limits in all 12 runs, and on CIC one sender causes 99.6% of the attacks. The high recall therefore says little about networks with many attackers. G1 stays open, and the network we had reserved for a final test was not opened.</p>

<h2>VII. Discussion</h2>
<p class="n"><i>Robust, but only at home.</i> The adversarial network resists changes on the network it was trained on. From CIC to UNSW it catches {pc(c.loc[(A, 'E03'), 'attack_recall'])} of unchanged and {pc(after[A, 'E03'])} of changed attacks. Robustness to a sender and robustness to a new network are different problems, and progress on one says little about the other.</p>
<p><i>Prior knowledge can replace training.</i> The allowed changes only increase three quantities. A model whose score cannot fall when they increase is safe against them by design. The monotone trees use this and need no adversarial training. They should be a standard baseline when the attacker model has this form. The network remains useful where sensor errors matter or the attacker can also reduce quantities.</p>
<p><i>Explanations answer another question.</i> SHAP values describe why the model gave a score. They do not say whether that score is right, and a confident error can come with a strong explanation. The values add up to the gap between the score and the average score of the background flows, so the strength is never smaller than this gap. It therefore partly measures how far a score is from average. This is a likely reason why it fails as an error flag, but we did not test it separately. The result fits that of Masood <i>et al.</i>, who studied how much explanations change, not how strong they are [14]. Interfaces for analysts should show an uncertainty value next to the explanation and should not present a strong explanation as evidence.</p>
<p><i>Validation on the source can mislead.</i> The G11 setting had the best source macro-F1 of all loss settings on both datasets and was the worst one in one transfer direction. Choosing on source data alone avoids leakage, but it gave us no warning of this.</p>
<p><i>Why G1 and G8 remain open.</i> Transfer to a new network failed in every setting tried without its labels. In the study of Section VI-K, such detectors raised 29% to 72% false alarms on average. Labels of the new network helped, but not reliably: within one capture they came close to the development mark, though not when the labels came from an earlier period, while on IoT-23 and HIKARI-2021 recall stayed low with 500 labels. Counts of recent traffic then removed nearly all missed attacks on CIC and UNSW, and what remained were bursts of false alarms (Section VI-R). A likely reason for the poor transfer, which we did not test, is that the same feature values mean different things on different networks. This would also explain G8: dropping features can remove unstable ones but cannot add what a new network needs, and no choice of features passed in every run. Finally, a pass needs one test on a network that played no part in development. Neither gap met its mark in development, not even with five source networks (Section VI-O), eight richer inputs (Section VI-P) or traffic counts with 2,000 labels in time order (Section VI-R), so no such test was run after the last development studies.</p>
<p><i>Failed claims need the same care as passed ones.</i> Without the 30-epoch controls we would have credited the loss with a gain that comes from training time. Without the rule to compare with the declared signal, we would have kept G2 as solved.</p>

<h2>VIII. Limitations and Threats to Validity</h2>
<p class="n"><i>Not fully blind.</i> Both datasets were used in earlier work of this project. Early versions of this project also used ToN-IoT and CSE-CIC-IDS2018; the final study uses only CIC-IDS2017 and UNSW-NB15. Our set-aside groups were unused in the development of this study, but not necessarily in earlier ones. The flows for the revised claims come from the same captures, and those claims were written after the first results were known. All networks served in several development studies, which makes the later results on them weaker evidence.</p>
<p><i>Seeds are not new data.</i> All seeds draw from one pool, and their final flows overlap: 240,000 draws contain {used["cic"]:,} different CIC and {used["unsw"]:,} different UNSW flows. Intervals over seeds do not describe variation between networks.</p>
<p><i>Near copies.</i> {pc(near['E01'])} of CIC and {pc(near['E02'])} of UNSW final flows equal a training flow in everything but duration.</p>
<p><i>Simulated attacks.</i> Changes were made to flow records, not to live traffic, and we did not check that each changed attack still works. The training search is short: on development attacks a search ten times longer lowered detection by up to {100 * longer["cic"]:.0f} points on CIC and {100 * longer["unsw"]:.0f} on UNSW. The G9 result holds for the tested budgets only.</p>
<p><i>Data quality.</i> CIC-IDS2017 has known errors in labels and flow construction [31], and each dataset comes from one laboratory.</p>
<p><i>Time-ordered tests.</i> The delay of one hour, the size of the time blocks and the share of flows open for labelling are assumptions. HIKARI-2021 could not be tested this way.</p>
<p><i>Limited claims beyond two datasets.</i> The tests of Section VI-J are single tests on one capture campaign each, and only the G2 pass is a clear positive result.</p>

<h2>IX. Conclusion</h2>
<p class="n">With limits fixed in advance, only one of our three claims held. Adversarial training over valid changes makes the detector robust within each dataset, although a simple monotone tree model does as well. Explanation strength should not be used to find wrong decisions. Within a dataset, entropy does that job. On a new network, an error checker and a fixed explanation budget with 1,000 labelled flows missed their marks. Reweighting the joint loss does not solve transfer between networks, while 500 labelled flows of the new network help far more than any loss. Tests on four further networks mostly failed, including easier claims for transfer and feature choice. In an exploratory study, richer features from raw captures improved one transfer direction with 500 labels but met neither mark, and labels limited to the past did not close the gap. Common domain adaptation methods did not close it either; most of the gain came from the 500 labels. Training on five networks did not reach the marks for transfer or feature choice on any of four further networks, and eight richer inputs did not help on the one network where they were tried. Counts of recent traffic let the detector catch more than {int(100 * to_a.recall.min())}% of attacks on CIC-IDS2017 and UNSW-NB15, but with labels in time order false alarms broke the limit in 11 of 12 runs. With labels from the whole period every run passed, so tests that ignore the order of labels can look too good. Future work should adapt the threshold when normal traffic changes, collect inputs that are measured the same way on every network, and test on a newly collected network that played no part in development.</p>
<h2>Reproducibility</h2>
<p class="n">We rebuilt both flow tables from the raw files and trained all {len(AR)} frozen detectors again on the same computer. The tables were identical, and every detector made the same decisions on the development and final flows. XGBoost and logistic regression match only when trained with one thread; with the two threads set in the configuration, up to {AR[AR.model == "xgboost"].filter(like="changed").max().max():,} of 40,000 decisions of one XGBoost model change. Code, protocol, hashes and result tables are in the project repository. [Repository link to be added after author approval.]</p>
<h2>References</h2><div class="refs">{"".join(f"<p>[{i}] {r}</p>" for i, r in enumerate(refs, 1))}</div>
</div></body></html>"""
page = DOC / "PAPER_IEEE_PROVISIONAL.html"
page.write_text(html, encoding="utf-8")
edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
if edge.exists():
    pdf = page.with_suffix(".pdf")
    subprocess.run([str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=120)
    print(pdf, pdf.stat().st_size)
