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


def plot_cross_benchmark_macro_f1(main_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = main_df[
        main_df["experiment"].astype(str).isin(["E1", "E2", "E3", "E4", "E5", "E6"])
    ].copy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=sub, x="experiment", y="macro_f1", hue="seed", ax=ax)
    ax.set_title("Cross-Benchmark Macro-F1 by Seed")
    ax.set_ylabel("Macro-F1")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_cross_benchmark_recall_fpr(main_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = main_df[
        main_df["experiment"].astype(str).isin(["E1", "E2", "E3", "E4", "E5", "E6"])
    ].copy()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    sns.barplot(data=sub, x="experiment", y="attack_recall", hue="seed", ax=axes[0])
    axes[0].set_title("Attack Recall")
    sns.barplot(data=sub, x="experiment", y="fpr", hue="seed", ax=axes[1])
    axes[1].set_title("False-Positive Rate")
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


def plot_attack_validity(attack_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot valid versus invalid perturbation counts for each attack type."""
    sub = attack_df.groupby("attack_type", as_index=False)[
        ["valid_count", "invalid_count"]
    ].sum()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(sub))
    ax.bar(x, sub["valid_count"], label="Valid")
    ax.bar(x, sub["invalid_count"], bottom=sub["valid_count"], label="Invalid")
    ax.set_xticks(x, sub["attack_type"])
    ax.set_ylabel("Perturbation count")
    ax.set_title("Valid vs Invalid Black-Box Perturbations")
    ax.legend()
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_attack_success_by_seed(attack_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = attack_df.groupby(["seed", "attack_type"], as_index=False)["evasion_rate_valid"].mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(
        data=sub,
        x="seed",
        y="evasion_rate_valid",
        hue="attack_type",
        marker="o",
        ax=ax,
    )
    ax.set_title("Valid-Only Attack Success by Seed")
    ax.set_ylabel("Evasion rate")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_attack_success_by_experiment(attack_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = attack_df.groupby(["experiment", "attack_type"], as_index=False)["evasion_rate_valid"].mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(
        data=sub,
        x="experiment",
        y="evasion_rate_valid",
        hue="attack_type",
        ax=ax,
    )
    ax.set_title("Valid-Only Attack Success by Experiment")
    ax.set_ylabel("Evasion rate")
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


def plot_shap_stability_by_condition(rel_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = rel_df.groupby("condition", as_index=False)[
        ["stability_cosine", "stability_overlap", "stability_spearman"]
    ].mean()
    melted = sub.melt(id_vars="condition", var_name="metric", value_name="score")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=melted, x="condition", y="score", hue="metric", ax=ax)
    ax.set_title("SHAP Stability by Condition")
    ax.set_ylabel("Similarity score")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_shap_fidelity_by_condition(rel_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = rel_df.groupby("condition", as_index=False)[
        ["top_drop", "random_drop", "fidelity_gap"]
    ].mean()
    melted = sub.melt(id_vars="condition", var_name="metric", value_name="probability_change")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=melted, x="condition", y="probability_change", hue="metric", ax=ax)
    ax.set_title("SHAP Fidelity by Condition")
    ax.set_ylabel("Mean probability change")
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


def plot_xai_latency_by_seed(xai_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = xai_df.groupby(["seed", "strategy"], as_index=False)["shap_time_s"].mean()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.lineplot(
        data=sub,
        x="seed",
        y="shap_time_s",
        hue="strategy",
        marker="o",
        ax=ax,
    )
    ax.set_title("SHAP Latency by Seed")
    ax.set_ylabel("SHAP time (s)")
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p


def plot_xai_capture(capture_df: pd.DataFrame, out_path: str | Path) -> Path:
    sub = capture_df.groupby("strategy", as_index=False)[
        ["pct_explained", "inspect_captured_by_risk_trigger"]
    ].mean()
    melted = sub.melt(id_vars="strategy", var_name="metric", value_name="rate")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(data=melted, x="strategy", y="rate", hue="metric", ax=ax)
    ax.set_title("Explanation Coverage and Risk Capture")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=200)
    plt.close(fig)
    return p
