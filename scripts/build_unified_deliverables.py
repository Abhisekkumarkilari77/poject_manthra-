"""Generate unified figures and notebooks/QACS_IDS_FINAL.ipynb from verified outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNIFIED = ROOT / "results" / "unified"
FIG_DIR = UNIFIED / "figures"


def generate_figures() -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generated = []

    status_path = UNIFIED / "final_report" / "unified_scientific_status.csv"
    if status_path.exists():
        df = pd.read_csv(status_path)
        colors = {"passed": "#2e7d32", "not_supported": "#c62828", "blocked": "#ef6c00", "not_evaluated": "#757575"}
        bar_colors = [colors.get(s, "#607d8b") for s in df["status"]]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.barh(df["gap"].astype(str) + ": " + df["name"], [1] * len(df), color=bar_colors)
        ax.set_xlim(0, 1.35)
        ax.set_xticks([])
        for idx, (_, row) in enumerate(df.iterrows()):
            ax.text(1.02, idx, row["status"], va="center", fontsize=9, fontweight="bold")
        ax.invert_yaxis()
        ax.set_title("QACS-IDS Unified Research Gap Completion Matrix")
        fig.tight_layout()
        out1 = FIG_DIR / "final_gap_completion_matrix.png"
        fig.savefig(out1, dpi=150)
        plt.close(fig)
        generated.append(str(out1.relative_to(ROOT)).replace("\\", "/"))

    shap_path = UNIFIED / "gap5" / "shap_precision_ablation.csv"
    if shap_path.exists():
        sdf = pd.read_csv(shap_path)
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        for (exp, seed, dt), grp in sdf.groupby(["experiment", "seed", "dtype"]):
            g = grp.sort_values("bg_samples")
            ax.plot(g["bg_samples"], g["additivity_rmse"], marker="o", label=f"{exp} s{seed} ({dt})")
        ax.axhline(0.001, color="red", linestyle="--", label="Gate limit (0.001)")
        ax.set_xlabel("Background samples")
        ax.set_ylabel("Additivity RMSE")
        ax.set_title("Gap 5: SHAP Additivity RMSE by Precision and Background Size")
        ax.legend(fontsize=8)
        fig.tight_layout()
        out2 = FIG_DIR / "shap_additivity_precision_ablation.png"
        fig.savefig(out2, dpi=150)
        plt.close(fig)
        generated.append(str(out2.relative_to(ROOT)).replace("\\", "/"))

    return generated


def generate_final_notebook() -> str:
    nb_path = ROOT / "notebooks" / "QACS_IDS_FINAL.ipynb"
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# QACS-IDS — Unified Scientific Evaluation Notebook\n",
                    "\n",
                    "This notebook loads verified artifacts from `results/unified/` produced by `scripts/run_complete_pipeline.py`.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import pandas as pd\n",
                    "from pathlib import Path\n",
                    "from IPython.display import display, Image\n",
                    "\n",
                    "UNIFIED = Path('../results/unified')\n",
                    "status = pd.read_csv(UNIFIED / 'final_report' / 'unified_scientific_status.csv')\n",
                    "display(status)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "for p in sorted((UNIFIED / 'figures').glob('*.png')):\n",
                    "    print(p.name)\n",
                    "    display(Image(filename=str(p)))\n",
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return str(nb_path.relative_to(ROOT)).replace("\\", "/")


if __name__ == "__main__":
    figs = generate_figures()
    nb = generate_final_notebook()
    print("Generated figures:", figs)
    print("Generated notebook:", nb)
