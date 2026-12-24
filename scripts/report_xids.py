"""Write the objective table, figures, scientific report and paper draft. All numbers come from results/xids/summary."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.xids import data  # noqa: E402

S, FIG = data.OUT / "summary", data.OUT / "figures"
EXP = {"E01": "CIC → CIC", "E02": "UNSW → UNSW", "E03": "CIC → UNSW", "E04": "UNSW → CIC"}
NAME = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest", "xgboost": "XGBoost",
        "lightgbm": "LightGBM", "lightgbm_defended": "LightGBM, defended", "net_base": "Network, plain", "net_gen": "Network + generalization",
        "net_rob": "Network + robustness", "net_exp": "Network + explanation", "net_gen_rob": "Network + gen. + rob.", "net_full": "Network, full loss"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
read = lambda n: pd.read_csv(S / f"{n}.csv")
p1 = lambda v: "–" if pd.isna(v) else f"{100 * v:.1f}%"
f3 = lambda v: "–" if pd.isna(v) else f"{v:.3f}"


def md(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


T, C, R, D, X, A, F = map(read, ("transfer", "comparisons", "robustness", "drift_strategies", "explanation", "ablation", "feature_shift"))
Z = T[T.protocol == "source_only"].set_index(["experiment", "model"])
AB = A.set_index(["experiment", "model"])
DR = D.set_index(["dataset", "model", "strategy"]).macro_f1
RB = R.set_index(["experiment", "strength", "attack", "queries", "model"])
EX = X.set_index(["experiment", "model", "condition"])
TA = pd.concat([pd.read_csv(p) for p in sorted(data.OUT.glob("evaluation_[0-9][0-9].csv"))]).query("protocol != 'source_only'")
BASE = list(data.config()["baselines"])
strong = lambda e, m: RB.loc[(e, "strong", "score", 200, m)]
E04 = C[C.experiment == "E04"]
E03_best = Z.loc["E03"].attack_recall.max()
flips = int(F.direction_flips.sum())

OBJECTIVES = [
    ("G8", "Shared features", "complete", "partly supported",
     f"Units and definitions now match, but {flips} of {len(F)} features point toward attack in one dataset and toward normal in the other."),
    ("G1", "Cross-dataset generalization", "complete", "not supported",
     f"CIC to UNSW fails: the best model catches {p1(E03_best)} of attacks. UNSW to CIC beats the selected tree baseline in {int((E04.ci95_low > 0).sum())} of 3 runs "
     f"but logistic regression in only {int((E04.gain_over_logistic_regression > 0).sum())} of 3 (mean difference {E04.gain_over_logistic_regression.mean():+.3f} macro-F1)."),
    ("G9", "Black-box robustness", "complete", "supported within one dataset, for flow records",
     f"Under strong changes and 200 score queries, attacks still caught rise from {p1(strong('E01', 'net_base').recall_after)} to {p1(strong('E01', 'net_full').recall_after)} on CIC "
     f"and from {p1(strong('E02', 'net_base').recall_after)} to {p1(strong('E02', 'net_full').recall_after)} on UNSW. UNSW remains weak."),
    ("G10", "Concept drift", "complete", "supported on CIC only",
     f"Retraining with 10% of past labels lifts LightGBM macro-F1 on later CIC days from {f3(DR['cic', 'lightgbm', 'static'])} to {f3(DR['cic', 'lightgbm', 'retrain_always'])}. "
     f"On UNSW it stays at {f3(DR['unsw', 'lightgbm', 'static'])} and {f3(DR['unsw', 'lightgbm', 'retrain_always'])}, where little drift was found."),
    ("G5", "Explanation reliability", "complete", "partly supported",
     f"Explanations pass additivity, deletion and random-label checks. Under strong valid changes LightGBM similarity falls to {f3(EX.loc[('E01', 'lightgbm', 'valid_change_strong')].cosine)} on CIC "
     f"and {f3(EX.loc[('E02', 'lightgbm', 'valid_change_strong')].cosine)} on UNSW. Wrong decisions get explanations about as strong as correct ones."),
    ("G11", "Joint optimization", "complete", "partly supported",
     f"The full loss improves robustness and explanation similarity ({f3(AB.loc[('E01', 'net_base')].explanation_cosine)} to {f3(AB.loc[('E01', 'net_full')].explanation_cosine)} on CIC, "
     f"{f3(AB.loc[('E02', 'net_base')].explanation_cosine)} to {f3(AB.loc[('E02', 'net_full')].explanation_cosine)} on UNSW) but costs clean macro-F1 "
     f"({100 * (AB.loc[('E01', 'net_full')].macro_f1 - AB.loc[('E01', 'net_base')].macro_f1):+.1f} and {100 * (AB.loc[('E02', 'net_full')].macro_f1 - AB.loc[('E02', 'net_base')].macro_f1):+.1f} points). "
     "The generalization term alone gave no clear gain."),
]


def figures():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999", "axes.axisbelow": True,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e5e5e5"})

    def grouped(ax, groups, series, labels):
        w = .8 / len(series)
        for i, (values, label) in enumerate(zip(series, labels)):
            bar = ax.bar([g - .4 + w * (i + .5) for g in range(len(groups))], values, w * .92, color=COLORS[i], label=label)
            ax.bar_label(bar, [f"{100 * v:.0f}" for v in values], fontsize=7, padding=1)
        ax.set_xticks(range(len(groups)), groups)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))

    fig, ax = plt.subplots(figsize=(7, 3))
    ms = ["logistic_regression", "lightgbm", "net_base", "net_full"]
    grouped(ax, list(EXP.values()), [[Z.loc[(e, m)].macro_f1 for e in EXP] for m in ms], [NAME[m] for m in ms])
    ax.set_ylabel("Macro-F1")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.18), fontsize=8)
    fig.savefig(FIG / "transfer.png", dpi=200, bbox_inches="tight")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    ms = ["lightgbm", "lightgbm_defended", "net_base", "net_full"]
    for ax, e in zip(axes, ("E01", "E02")):
        grouped(ax, ["LightGBM", "LightGBM\ndefended", "Network\nplain", "Network\nfull loss"],
                [[strong(e, m).recall_before for m in ms], [strong(e, m).recall_after for m in ms]], ["Before changes", "After strong changes"])
        ax.set_title(EXP[e], fontsize=9)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("Attacks caught")
    axes[0].legend(ncol=2, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.1), fontsize=8)
    fig.savefig(FIG / "robustness.png", dpi=200, bbox_inches="tight")

    perf, win = read("drift_performance").query("model == 'lightgbm'"), read("drift_windows").query("model == 'lightgbm'")
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.6))
    for ax, n, title in zip(axes, ("cic", "unsw"), ("CIC-IDS2017, 6 to 7 July", "UNSW-NB15, 18 February")):
        for c, s, label in zip(COLORS, ("static", "recalibrate", "retrain_always", "retrain_on_alarm"), ("No update", "Recalibrate", "Retrain every window", "Retrain on alarm")):
            q = perf[(perf.dataset == n) & (perf.strategy == s)]
            ax.plot(q.window, q.error, "-o", color=c, lw=2, ms=4, label=label)
        ax.set_xticks(range(12), [pd.Timestamp(t).strftime("%d %b\n%H:%M") for t in win[win.dataset == n].start], fontsize=7)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_ylabel("Wrong decisions")
        ax.set_ylim(0)
    axes[0].legend(ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "drift.png", dpi=200)

    imp = read("importance").query("model == 'lightgbm'")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    for ax, e in zip(axes, ("E01", "E02")):
        q = imp[imp.experiment == e].sort_values("mean_abs_shap")
        ax.barh(q.feature, q.mean_abs_shap, .65, color=COLORS[0])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x")
        ax.set_title(EXP[e] + ", LightGBM", fontsize=9)
        ax.set_xlabel("Mean |SHAP| (log-odds)")
    fig.tight_layout()
    fig.savefig(FIG / "importance.png", dpi=200)
    plt.close("all")


def tables() -> dict:
    ms = BASE + ["net_base", "net_rob", "net_full"]
    out = dict(
        transfer=md([[NAME[m]] + [f"{f3(Z.loc[(e, m)].macro_f1)} / {p1(Z.loc[(e, m)].attack_recall)} / {p1(Z.loc[(e, m)].fpr)}" for e in EXP] for m in ms],
                    ["Model"] + list(EXP.values())),
        auc=md([[NAME[m]] + [f3(Z.loc[(e, m)].roc_auc) for e in EXP] for m in ms], ["Model"] + list(EXP.values())),
        gains=md([[EXP[r.experiment], r.seed, NAME[r.proposed], NAME[r.baseline], f"{r.macro_f1_gain:+.3f} [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}]",
                   f"{NAME[r.best_baseline_on_target]}: {r.gain_over_best_baseline:+.3f}"] for r in C.sort_values(["experiment", "seed"]).itertuples()],
                 ["Direction", "Seed", "Chosen network", "Chosen baseline", "Macro-F1 gain [95% interval]", "Against the best baseline on this test"]),
        robustness=md([[EXP[e], NAME[m], p1(strong(e, m).recall_before)] + [p1(RB.loc[(e, s, a, q, m)].recall_after) for s, a, q in
                       (("mild", "transfer", 0), ("mild", "score", 200), ("strong", "transfer", 0), ("strong", "decision", 200), ("strong", "score", 200))]
                       for e in EXP for m in ("lightgbm", "lightgbm_defended", "net_base", "net_full")],
                      ["Direction", "Model", "Caught before", "Mild, transfer", "Mild, score", "Strong, transfer", "Strong, decision", "Strong, score"]),
        drift=md([[{"cic": "CIC", "unsw": "UNSW"}[n], NAME[m]] + [f3(DR[n, m, s]) for s in ("reference", "static", "recalibrate", "retrain_always", "retrain_on_alarm")]
                  for n in ("cic", "unsw") for m in ("lightgbm", "net_full")],
                 ["Dataset", "Model", "Earlier days", "No update", "Recalibrate", "Retrain every window", "Retrain on alarm"]),
        explanation=md([[EXP[e], NAME[m], f3(EX.loc[(e, m, "noise")].cosine), f3(EX.loc[(e, m, "valid_change_strong")].cosine), f3(EX.loc[(e, m, "valid_change_strong")].top3_overlap),
                         f3(EX.loc[(e, m, "reliability")].random_label_cosine), f"{EX.loc[(e, m, 'reliability')].deletion_top3:.1f} / {EX.loc[(e, m, 'reliability')].deletion_random3:.1f}"]
                        for e in EXP for m in ("lightgbm", "lightgbm_defended", "net_base", "net_full")],
                       ["Direction", "Model", "Cosine, noise", "Cosine, strong change", "Top-3 overlap, strong change", "Cosine to random-label model", "Score change, top 3 / random 3 removed"]),
        ablation=md([[EXP[r.experiment], NAME[r.model], f3(r.macro_f1), f3(r.roc_auc), p1(r.recall_before), p1(r.recall_after), f3(r.explanation_cosine)] for r in A.itertuples()],
                    ["Direction", "Loss", "Macro-F1", "ROC-AUC", "Caught before", "Caught after 50 queries", "Explanation cosine"]),
        features=md([[f"`{r.feature}`", f"{r.ks_all:.2f}", f"{r.attack_auc_cic:.2f}", f"{r.attack_auc_unsw:.2f}", "yes" if r.direction_flips else "no"] for r in F.itertuples()],
                    ["Feature", "KS distance", "Attack AUC, CIC", "Attack AUC, UNSW", "Direction flips"]),
        without=md([[n.replace("_", " ")] + [f3(Z.loc[(e, n)].macro_f1) for e in EXP] for n in ("lightgbm", "without_bytes", "without_duration", "without_protocol", "without_direction")],
                   ["LightGBM inputs"] + list(EXP.values())),
        target_aware=md([[EXP[r.experiment], r.seed, NAME[r.model], f3(Z_seed(r, "macro_f1")), f3(r.macro_f1), p1(r.attack_recall), p1(r.fpr)] for r in TA.sort_values(["experiment", "seed"]).itertuples()],
                        ["Direction", "Seed", "Network", "Zero-shot macro-F1", "With unlabelled target flows", "Attack recall", "False positives"]),
        cost=md([[NAME[m], f"{Z.xs(m, level='model').microseconds_per_flow.mean():.1f}", f"{Z.xs(m, level='model').model_kb.mean():.0f}"] for m in ms],
                ["Model", "Microseconds per flow", "Size, KB"]),
        objectives=md([o for o in OBJECTIVES], ["ID", "Objective", "Software", "Evidence", "Finding"]))
    return out


def Z_seed(r, key):
    d = pd.read_csv(data.OUT / f"evaluation_{r.seed}.csv")
    return d[(d.experiment == r.experiment) & (d.model == r.model) & (d.protocol == "source_only")][key].iloc[0]


def main():
    pd.DataFrame(OBJECTIVES, columns=["id", "objective", "software", "evidence", "finding"]).to_csv(S / "objectives.csv", index=False)
    figures()
    import gaps_xids  # it imports this module for the shared numbers
    t = {**tables(), **gaps_xids.build()}
    for template, target in (("report", data.ROOT / "FINAL_SCIENTIFIC_REPORT.md"), ("paper", data.ROOT / "docs/PAPER_DRAFT_TWO_DATASETS.md")):
        path = data.ROOT / f"docs/templates/xids_{template}.md"
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for k, v in t.items():
                text = text.replace("{{" + k + "}}", v)
            assert "{{" not in text, "unfilled table"
            target.write_text(text, encoding="utf-8")
    for k in ("objectives", "robustness", "target_aware", "without", "cost"):
        print("\n" + t[k])


if __name__ == "__main__":
    main()
