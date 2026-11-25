"""Publication-grade figure generators (Phases 7, 9, 12, 13)."""

from pathlib import Path
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_cross_benchmark_heatmap(main_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot 3x3 source x target Macro-F1 heatmap (within-dataset + E1-E6)."""
    sub = main_df.groupby(["source", "target"], as_index=False)["macro_f1"].mean()
    piv = sub.pivot(index="source", columns="target", values="macro_f1")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.0, vmax=1.0, ax=ax)
    ax.set_title("Cross-Benchmark Macro-F1 (Source -> Target)")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_rc(curves: dict, path: str | Path, title: str = "Risk-Coverage Curve") -> Path:
    """Plot selective risk vs coverage curves with target coverage markers."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, (c, r) in curves.items():
        if len(c) == 1:
            ax.scatter(c, r, label=name, zorder=5, s=60)
        else:
            ax.plot(c, r, label=name, linewidth=2)
    for v in (0.5, 0.7, 0.8, 0.9):
        ax.axvline(v, ls=":", c="grey", lw=0.8)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (Accepted Error Rate)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_attack_vs_budget(attack_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot valid-only evasion success rate vs query budget Q across attack types."""
    sub = attack_df.groupby(["attack_type", "budget"], as_index=False)["evasion_rate_valid"].mean()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for atk, grp in sub.groupby("attack_type"):
        grp = grp.sort_values("budget")
        ax.plot(grp["budget"], grp["evasion_rate_valid"], marker="o", linewidth=2, label=atk)
    ax.set_xlabel("Query Budget (Q)")
    ax.set_ylabel("Valid-Only Evasion Rate")
    ax.set_title("Black-Box Attack Evasion vs Query Budget")
    ax.legend()
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_shap_reliability(rel_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot 4-dimension SHAP reliability across input conditions."""
    sub = rel_df.groupby("condition", as_index=False)[
        ["fidelity_gap", "stability_cosine", "consistency_cosine", "stability_overlap"]
    ].mean()
    melted = sub.melt(id_vars="condition", var_name="dimension", value_name="score")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=melted, x="condition", y="score", hue="dimension", ax=ax)
    ax.set_title("SHAP Reliability Across Conditions")
    ax.set_ylabel("Score")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_xai_latency(xai_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Compare SHAP compute time & % flows explained across XAI trigger strategies."""
    sub = xai_df.groupby("strategy", as_index=False)[["shap_time_s", "pct_explained"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    sns.barplot(data=sub, x="strategy", y="shap_time_s", ax=axes[0])
    axes[0].set_title("Mean SHAP Compute Time (s)")
    sns.barplot(data=sub, x="strategy", y="pct_explained", ax=axes[1])
    axes[1].set_title("Fraction of Flows Explained")
    axes[1].set_ylim(0, 1.05)
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p
