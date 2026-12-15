"""Figures generated from the same tables as the report."""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from common import FIG

NAVY = "#153752"
TEAL = "#087d79"
ORANGE = "#b24a22"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b6cad4",
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.titleweight": "bold",
    }
)


def finish(f, name):
    f.tight_layout()
    f.savefig(FIG / (name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(f)


def transfer(df):
    f, ax = plt.subplots(figsize=(8, 4.3))
    y = np.arange(len(df))
    ax.hlines(y, 100 * df.within, 100 * df.cross, color="#bad0db", lw=3)
    for name, label, color in (
        ("within", "Source holdout", NAVY),
        ("cross", "Target", TEAL),
    ):
        ax.scatter(100 * df[name], y, label=label, color=color, s=68, zorder=3)
    for i, r in enumerate(df.itertuples()):
        ax.text(
            98,
            i,
            f"{r.effect*100:+.2f} pp",
            ha="left",
            va="center",
            color=ORANGE if r.effect < 0 else TEAL,
        )
    ax.set_yticks(
        y,
        [
            f"{r.experiment}    {r.source.upper()} → {r.target.upper()}"
            for r in df.itertuples()
        ],
    )
    ax.invert_yaxis()
    ax.set(xlim=(0, 115), xticks=[0, 20, 40, 60, 80], xlabel="Macro-F1 (%)")
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.01))
    ax.set_title("Transfer across benchmarks", loc="left", pad=16)
    finish(f, "transfer_effects")


def fusion(df):
    f, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, label, color in [
        ("A1_U_only", "U", NAVY),
        ("A2_D_only", "D", ORANGE),
        ("A3_V_only", "V · ties", "#77869d"),
        ("A7_U_D_V", "A7", TEAL),
    ]:
        z = df[df.method == name].groupby("level").selective_risk.mean()
        ax.plot(
            z.index,
            100 * z,
            "o-",
            color=color,
            lw=2.8 if label == "A7" else 1.6,
            label=label,
        )
    ax.set(
        xlabel="Requested coverage (%)",
        ylabel="Accepted error (%)",
        xticks=[50, 70, 80, 90],
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_title("Error at matched coverage", loc="left", pad=16)
    ax.legend(frameon=False, ncol=4, loc="lower right", bbox_to_anchor=(1, 1.01))
    finish(f, "risk_coverage")


def workload(df):
    f, ax = plt.subplots(figsize=(7.5, 4))
    df = df.sort_values("coverage", ascending=False)
    for col, label, color in [
        ("overall_auto_attack_recall", "Detected", TEAL),
        ("attack_inspection_rate", "Referred", NAVY),
        ("attack_escape_rate", "Missed", ORANGE),
    ]:
        ax.plot(
            (1 - df.coverage) * 100,
            df[col] * 100,
            marker="o",
            lw=2,
            color=color,
            label=label,
        )
    ax.set(
        xlabel="All traffic sent for review (%)",
        ylabel="Share of attacks (%)",
        xticks=[0, 10, 20, 30],
        ylim=(0, 100),
    )
    ax.grid(axis="y", alpha=0.18)
    ax.set_title("Attack outcomes", loc="left", pad=16)
    ax.legend(frameon=False, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.01))
    finish(f, "workload_and_missed_attacks")
