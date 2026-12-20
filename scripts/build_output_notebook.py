"""Build notebooks/OUTPUT.ipynb matching QACS_IDS_Colab_and_Jupyter.ipynb style.

Uses rich display_data outputs (text/markdown headers, text/html pandas tables,
and embedded image/png figures) from verified repository CSVs, JSONs, and PNGs.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "notebooks" / "OUTPUT.ipynb"


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.splitlines()]}


def _rich_cell(code: str, ns_exec: dict) -> dict:
    outputs: list[dict] = []

    def _display_md(md_str: str) -> None:
        outputs.append(
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {"text/markdown": [md_str], "text/plain": [md_str]},
            }
        )

    def _display_df(df: pd.DataFrame) -> None:
        html = df.to_html(border=0, classes="dataframe", index=False)
        outputs.append(
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {"text/html": [html], "text/plain": [df.to_string(index=False)]},
            }
        )

    def _display_img(rel_path: str, caption: str = "") -> None:
        p = ROOT / rel_path
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            outputs.append(
                {
                    "output_type": "display_data",
                    "metadata": {},
                    "data": {"image/png": b64, "text/plain": [f"<Image: {caption or rel_path}>"]},
                }
            )

    env = {
        "ROOT": ROOT,
        "pd": pd,
        "Path": Path,
        "json": json,
        "show_md": _display_md,
        "show_df": _display_df,
        "show_img": _display_img,
    }
    env.update(ns_exec)
    exec(code, env)

    return {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": outputs,
        "source": [ln + "\n" for ln in code.splitlines()],
    }


def main() -> None:
    cells = [
        _md(
            "# QACS-IDS | Complete Verified Outputs & Accuracies\n\n"
            "**18 frozen runs across six transfer directions (`E1`–`E6`) + LODO (`L1`–`L3`) + `F_COMMON_V2` + `9,000`-pair Gap 5** · "
            "`CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT`."
        ),
        _md("## 1. Final 8-Gap Completion Matrix"),
        _rich_cell(
            "df = pd.read_csv(ROOT / 'results/final_resolution/final_report/FINAL_GAP_COMPLETION_MATRIX.csv')\n"
            "show_md('### Final Scientific Status Across Gaps 1–8')\n"
            "show_df(df)\n"
            "show_img('results/unified/figures/final_gap_completion_matrix.png', 'Final Gap Completion Matrix')",
            {},
        ),
        _md("## 2. Gap 1 — Cross-Benchmark Transfer (`E1`–`E6` Accuracies, Macro-F1, Recall, FPR, ROC-AUC)"),
        _rich_cell(
            "g1 = pd.read_csv(ROOT / 'results/v3/gap1/tables/gap1_6dir_summary.csv')\n"
            "cols = ['experiment','source','target','accuracy_mean','macro_f1_mean','attack_recall_mean','fpr_mean','roc_auc_mean','coverage_mean','selective_risk_mean','fpr_accepted_mean']\n"
            "show_md('### Original 200-Tree Random Forest (`E1`–`E6`)')\n"
            "show_df(g1[cols].round(4))\n"
            "show_img('results/v3/gap1/figures/cross_benchmark_6dir.png', 'Gap 1 Cross-Benchmark 6-Direction')\n"
            "rc = pd.read_csv(ROOT / 'results/replacement_classifier/step2-step3-full-20261220/metrics/target_summary.csv')\n"
            "show_md('### Replacement Classifier (`HistGradientBoosting` / `ExtraTrees`, `0/36` Gate Passes)')\n"
            "show_df(rc[['experiment','source_fpr_cap','mean_balanced_accuracy','mean_attack_recall','mean_fpr','gate_passes','gate_evaluations']].round(4))\n"
            "lodo = pd.read_csv(ROOT / 'results/root_cause_fix/gap1/gap1_lodo_fresh_results.csv')\n"
            "show_md('### Fresh Leave-One-Domain-Out (`L1`–`L3`)')\n"
            "show_df(lodo.groupby('experiment', as_index=False)[['balanced_accuracy','attack_recall','fpr','roc_auc']].mean().round(4))\n"
            "fc = pd.read_csv(ROOT / 'results/root_cause_fix/f_common_v2/f_common_v2_feasibility.csv')\n"
            "show_md('### `F_COMMON_V2` (14 Harmonized CSV Features) Feasibility')\n"
            "show_df(fc[['experiment','model','balanced_accuracy','attack_recall','fpr','roc_auc','gate_pass']].round(4))\n"
            "v11 = pd.read_csv(ROOT / 'results/gap1_v11_optimized/screening/gap1_v11_screening_results.csv')\n"
            "v11_eff = pd.read_csv(ROOT / 'results/gap1_v11_optimized/efficiency/training_and_inference_efficiency.csv')\n"
            "show_md('### Gap 1 V11 (`F01`–`F05` Screening & Computational Efficiency)')\n"
            "show_df(v11.groupby(['config','model'], as_index=False)[['balanced_accuracy','attack_recall','fpr','roc_auc']].mean().round(4))\n"
            "show_df(v11_eff.groupby('model', as_index=False)[['fit_time_s','throughput_flows_per_s','peak_mem_mb','model_bytes']].mean().round(2))\n"
            "adv_s = pd.read_csv(ROOT / 'results/advanced_v7/protocol_S_results.csv')\n"
            "adv_u = pd.read_csv(ROOT / 'results/advanced_v7/protocol_U_results.csv')\n"
            "show_md('### Advanced V7 (`Protocol S` Source-Only & `Protocol U` CORAL + EM)')\n"
            "show_df(adv_s.groupby(['experiment','source_fpr_cap'], as_index=False)[['balanced_accuracy','attack_recall','fpr','roc_auc']].mean().round(4))\n"
            "show_df(adv_u.groupby(['experiment','source_fpr_cap'], as_index=False)[['balanced_accuracy','attack_recall','fpr','roc_auc']].mean().round(4))",
            {},
        ),
        _md("## 3. Gap 2 — Three-Signal Risk Fusion, `V_soft`, & `V_pca + I2` Residual Fusion"),
        _rich_cell(
            "g2 = pd.read_csv(ROOT / 'results/unified/gap2/v_soft_ablation_18runs.csv')\n"
            "show_md('### `V_soft` 18-Run Mean AURC, Error-Detection AUROC, and Collapse Rate')\n"
            "show_df(g2.groupby('method', as_index=False)[['aurc','error_auroc','collapsed']].mean().round(4))\n"
            "g2_imp = pd.read_csv(ROOT / 'results/hybrid_gaps/gap2/gap2_improved_ablation.csv')\n"
            "show_md('### Improved `D + Rank-2 V_pca` (`I2: +7.76%` Relative Gain vs. `D_only`)')\n"
            "show_df(g2_imp.groupby('config', as_index=False)[['aurc','rel_gain_vs_d_pct','error_auroc','collapsed']].mean().round(4))\n"
            "show_md('### Paired Bootstrap 95% CI & Holm-Adjusted Wilcoxon Tests')\n"
            "show_df(pd.read_csv(ROOT / 'results/hybrid_gaps/gap2/gap2_improved_stats.csv').round(4))",
            {},
        ),
        _md("## 4. Gap 3 — Selective Prediction (`P6` & Exact Conformal/Pareto `P_I2_Pareto`)"),
        _rich_cell(
            "g3 = pd.read_csv(ROOT / 'results/unified/gap3/selective_v_soft_18runs.csv')\n"
            "show_md('### Selective Policies (`P1`, `P3`, `P5`, `P6 Class-Conditional V_soft`)')\n"
            "show_df(g3.groupby(['target_coverage','policy'], as_index=False)[['coverage','auto_recall','accepted_recall','accepted_fpr','auto_recall_loss']].mean().round(4))\n"
            "g3_par = pd.read_csv(ROOT / 'results/hybrid_gaps/gap3/per_run_metrics.csv')\n"
            "show_md('### Split Conformal + Exact Discrete Pareto (`P_I2_Pareto`: `18/18` Zero Recall Loss)')\n"
            "show_df(g3_par.groupby(['target_coverage','policy'], as_index=False)[['coverage','accepted_fpr','auto_recall','auto_recall_loss','passes_fpr_cap','passes_zero_recall_loss']].mean().round(4))",
            {},
        ),
        _md("## 5. Gap 4 — Measurement Robustness (Mild Noise Paired 95% CI)"),
        _rich_cell(
            "g4 = pd.read_csv(ROOT / 'results/final_resolution/gap4/FINAL_ROBUSTNESS_RESULTS.csv')\n"
            "show_md('### Paired Clean-vs-Noisy Non-Inferiority Across All 18 Runs (`<= 0.05` Limit)')\n"
            "show_df(g4[['experiment','seed','matched_pairs','balanced_loss','balanced_loss_ci95_upper','recall_loss_ci95_upper','fpr_gain_ci95_upper']].round(4))",
            {},
        ),
        _md("## 6. Gap 5 — SHAP Reliability (`500` Pairs/Run + Mixed-Class Normalized Fidelity `X3`)"),
        _rich_cell(
            "g5 = pd.read_csv(ROOT / 'results/root_cause_fix/gap5/gap5_500_reliability.csv')\n"
            "show_md('### 500-Pair Path-Dependent TreeSHAP Additivity, Randomisation & Stability Across 18 Runs')\n"
            "show_df(g5[['experiment','seed','n_pairs','additivity_rmse','model_randomisation_cosine','stability_cosine','correct_mean','incorrect_mean']].round(6))\n"
            "g5_mix = pd.read_csv(ROOT / 'results/hybrid_gaps/gap5/extension_results.csv')\n"
            "show_md('### Mixed `250 Benign + 250 Attack` Cohort (`18/18` Defined, Normalized `X3`)')\n"
            "show_df(g5_mix[['experiment','seed','n_benign','n_attack','x1_mixed_orig_sep','x3_mixed_norm_sep','additivity_rmse','rand_cosine']].round(6))\n"
            "show_img('results/unified/figures/shap_additivity_precision_ablation.png', 'SHAP Additivity Precision Ablation')",
            {},
        ),
        _md("## 7. Gaps 6, 7 & 8 — XAI Cost, Leakage Audits & Feature Compatibility"),
        _rich_cell(
            "show_md('### Gap 6: Risk-Triggered XAI Cost & Fidelity')\n"
            "show_df(pd.read_csv(ROOT / 'results/final_resolution/gap6/FINAL_XAI_EFFICIENCY_RESULTS.csv').round(6))\n"
            "g7 = json.loads((ROOT / 'results/final_resolution/gap7/FINAL_LEAKAGE_AUDIT.json').read_text())\n"
            "g8 = json.loads((ROOT / 'results/final_resolution/gap8/FINAL_FEATURE_COMPATIBILITY.json').read_text())\n"
            "show_md('### Gap 7 (Leakage Audits) & Gap 8 (Feature Contract) Summary')\n"
            "show_df(pd.DataFrame([\n"
            "    {'gap': 7, 'audit_files': g7['audit_files'], 'passed': g7['passed'], 'violations': g7['violations'], 'status': g7['status']},\n"
            "    {'gap': 8, 'audit_files': 3, 'passed': 3 if g8['all_3_datasets_present'] else 0, 'violations': 0, 'status': g8['status']}\n"
            "]))",
            {},
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NB_PATH.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote rich OUTPUT.ipynb ({len(cells)} cells)")


if __name__ == "__main__":
    main()
