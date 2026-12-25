"""Figures for the final study, drawn from saved results only. Writes results/xids/final/figures/*.png."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

OUT = ROOT / "results/xids/final"
FIG = OUT / "figures"
C = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.titlesize": 8.5, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 200})
TITLE = {"E01": "CIC → CIC", "E02": "UNSW → UNSW", "E03": "CIC → UNSW", "E04": "UNSW → CIC"}
DET = {"lightgbm": "LightGBM", "net_full": "Network"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    s, g = pd.read_parquet(OUT / "g5_final_signals.parquet"), pd.read_csv(OUT / "final_g5.csv")
    sign = g.set_index(["experiment", "seed", "detector", "signal"]).sign
    curves = [("strength", "Explanation strength", C[0]), ("entropy", "Entropy", C[1]), ("disagreement", "Disagreement", C[2])]
    for kind in ("roc", "precision_recall", "threshold"):
        fig, ax = plt.subplots(2, 4, figsize=(7.4, 3.9), sharex=True, sharey=True)
        for i, d in enumerate(DET):
            for j, e in enumerate(TITLE):
                a = ax[i, j]
                for sig, label, color in curves:
                    x, ys = np.linspace(0, 1, 101), []
                    for seed, t in s[(s.experiment == e) & (s.detector == d)].groupby("seed"):
                        v = sign[e, seed, d, sig] * t[sig]
                        if kind == "precision_recall":
                            p, r, _ = precision_recall_curve(t.wrong, v, sample_weight=t.weight)
                            ys.append(np.interp(x, r[::-1], p[::-1]))
                        else:
                            f, r, _ = roc_curve(t.wrong, v)
                            ys.append(np.interp(x, f, r))
                    a.plot(x, np.mean(ys, 0), color=color, lw=1.6, label=label)
                if kind == "roc":
                    a.plot([0, 1], [0, 1], color=MUTED, lw=.7, ls=":")
                    a.plot([.2, .2, 0], [1, .8, .8], color=INK, lw=.8, ls="--")
                if kind == "threshold":
                    a.set_xlim(0, .5)
                    a.axhline(.8, color=INK, lw=.8, ls="--")
                    a.axvline(.2, color=INK, lw=.8, ls="--")
                a.set_title(f"{DET[d]}, {TITLE[e]}", fontsize=7.5)
        fig.supxlabel({"roc": "Correct decisions flagged", "precision_recall": "Wrong decisions flagged (recall)", "threshold": "Correct decisions flagged as the threshold moves"}[kind], fontsize=8, color=MUTED)
        fig.supylabel({"roc": "Wrong decisions flagged", "precision_recall": "Precision", "threshold": "Wrong decisions flagged"}[kind], fontsize=8, color=MUTED)
        fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .94))
        fig.savefig(FIG / f"g5_{kind}.png")
        plt.close(fig)
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 3.6))
    for i, d in enumerate(DET):
        for j, e in enumerate(TITLE):
            t = s[(s.experiment == e) & (s.detector == d)]
            bins = np.linspace(0, np.quantile(t.strength, .995), 30)
            for w, color, label in ((0, C[0], "Correct"), (1, C[1], "Wrong")):
                ax[i, j].hist(t.strength[t.wrong == w], bins, density=True, histtype="step", color=color, lw=1.4, label=label)
            ax[i, j].set_title(f"{DET[d]}, {TITLE[e]}", fontsize=7.5)
            ax[i, j].set_yticks([])
    fig.supxlabel("Explanation strength (sum of absolute SHAP values)", fontsize=8, color=MUTED)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(FIG / "g5_distribution.png")
    plt.close(fig)

    w = pd.read_csv(OUT / "summary_strongest_attack.csv")
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
    names = [("adv_atk_pair", "Adversarial (ours)", C[0]), ("net_full", "Joint loss", C[1]), ("lightgbm", "LightGBM", C[2])]
    for a, e in zip(ax, ("E01", "E02")):
        for n, label, color in names:
            t = w[(w.experiment == e) & (w.model == n)].groupby("strength").recall_after.agg(["mean", "min", "max"])
            a.fill_between(t.index, t["min"], t["max"], color=color, alpha=.15, lw=0)
            a.plot(t.index, t["mean"], color=color, lw=1.8, marker="o", ms=4, label=label)
        a.axhline(.7, color=INK, lw=.8, ls="--")
        a.set_title(TITLE[e])
        a.set_ylim(0, 1)
        a.set_xticks([1.5, 3, 5, 8])
    ax[0].set_ylabel("Attacks still caught")
    fig.supxlabel("Largest allowed change (times)", fontsize=8, color=MUTED)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=6.3, columnspacing=1, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(FIG / "g9_strength.png")
    plt.close(fig)

    h = pd.read_csv(OUT / "dev_training_history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.4), sharey=True)
    for a, (src, title) in zip(ax, (("cic", "Trained on CIC"), ("unsw", "Trained on UNSW"))):
        for n, label, color in (("full_fixed", "Fixed weights, 12 epochs", C[1]), ("within_long", "Class loss x4, 30 epochs", C[0])):
            t = h[(h.model == n) & (h.source == src)].groupby("epoch")["class"].mean()
            a.plot(t.index + 1, t, color=color, lw=1.8, label=label)
        a.set_title(title)
        a.set_xlabel("Epoch")
        a.set_ylim(0, .5)
    ax[0].set_ylabel("Class loss (training)")
    ax[0].legend()
    save(fig, "g11_convergence")


if __name__ == "__main__":
    main()
