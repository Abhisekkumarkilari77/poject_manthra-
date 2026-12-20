"""Emergency 30-minute unified scientific experiments across all 18 frozen runs.

Runs additively on existing frozen bundles without modifying historical files:
1. Phase 2 (Gap 5): Path-dependent TreeSHAP numerical additivity across all 18 runs.
2. Phase 3 (Gap 2): Source-fitted V_soft continuous consistency & fusion across 18 runs.
3. Phase 4 (Gap 3): Class-conditional & constrained selective policies across 18 runs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.selective_policies import class_conditional_accept, evaluate_selective_mask
from src.defense.soft_consistency import SoftConsistencyEstimator
from src.evaluation.remaining_replay import iter_all_18_bundles
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

UNIFIED = ROOT / "results" / "unified"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    sorted_err = errors[order]
    n = len(sorted_err)
    if n == 0:
        return 0.0
    cum_err = np.cumsum(sorted_err) / np.arange(1, n + 1)
    return float(np.mean(cum_err))


def main() -> None:
    t0 = time.perf_counter()
    (UNIFIED / "gap5").mkdir(parents=True, exist_ok=True)
    (UNIFIED / "gap2").mkdir(parents=True, exist_ok=True)
    (UNIFIED / "gap3").mkdir(parents=True, exist_ok=True)

    shap_rows: list[dict] = []
    gap2_rows: list[dict] = []
    gap3_rows: list[dict] = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        print(f"[run] {exp} seed={seed} ({src} -> {tgt})", flush=True)
        system = bundle["system"]
        rf = system.clf
        X_train = np.asarray(bundle["s_train"].X, dtype=np.float64)
        s_val = bundle["s_val"]

        # --- Phase 2: Path-dependent TreeSHAP numerical additivity ---
        X_eval = np.asarray(system.pre.transform(test.raw.iloc[:250]), dtype=np.float64)
        t_s = time.perf_counter()
        expl = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
        sv = expl.shap_values(X_eval, check_additivity=False)
        if isinstance(sv, list):
            phi = np.asarray(sv[1], dtype=np.float64)
        elif sv.ndim == 3:
            phi = np.asarray(sv[:, :, 1], dtype=np.float64)
        else:
            phi = np.asarray(sv, dtype=np.float64)
        ev = np.asarray(expl.expected_value, dtype=np.float64)
        base = float(ev[1] if ev.size > 1 else ev.reshape(-1)[0])
        preds = np.asarray(rf.predict_proba(X_eval), dtype=np.float64)[:, 1]
        recon = base + np.sum(phi, axis=1)
        abs_err = np.abs(preds - recon)
        shap_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "source": src,
                "target": tgt,
                "method": "tree_path_dependent",
                "n_samples": len(X_eval),
                "additivity_mean_error": float(np.mean(abs_err)),
                "additivity_max_error": float(np.max(abs_err)),
                "additivity_rmse": float(np.sqrt(np.mean((preds - recon) ** 2))),
                "elapsed_s": round(time.perf_counter() - t_s, 3),
            }
        )

        # --- Phase 3: V_soft continuous consistency & fusion ---
        v_est = SoftConsistencyEstimator().fit(X_train)

        # Source validation (for source-only fitting of logistic fusion & thresholds)
        d_src = system.decide(s_val.raw)
        X_src = np.asarray(system.pre.transform(s_val.raw), dtype=np.float64)
        v_src = v_est.score(X_src)
        u_src = np.asarray(d_src["U"], dtype=np.float64)
        dom_src = np.asarray(d_src["D"], dtype=np.float64)
        y_src_true = np.asarray(s_val.y, dtype=int)
        y_src_pred = np.asarray(d_src["label"], dtype=int)
        err_src = (y_src_pred != y_src_true).astype(int)

        # Target evaluation
        d_tgt = system.decide(test.raw)
        X_tgt = np.asarray(system.pre.transform(test.raw), dtype=np.float64)
        v_tgt = v_est.score(X_tgt)
        u_tgt = np.asarray(d_tgt["U"], dtype=np.float64)
        dom_tgt = np.asarray(d_tgt["D"], dtype=np.float64)
        v_orig_tgt = np.asarray(d_tgt["V"], dtype=np.float64)
        r_orig_tgt = np.asarray(d_tgt["R"], dtype=np.float64)
        y_tgt_true = np.asarray(test.y, dtype=int)
        y_tgt_pred = np.asarray(d_tgt["label"], dtype=int)
        err_tgt = (y_tgt_pred != y_tgt_true).astype(int)

        # Fit logistic fusion strictly on source validation
        X_fus_src = np.column_stack([u_src, dom_src, v_src])
        X_fus_tgt = np.column_stack([u_tgt, dom_tgt, v_tgt])
        if len(np.unique(err_src)) >= 2:
            lr = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
            lr.fit(X_fus_src, err_src)
            r_log_vsoft_src = lr.predict_proba(X_fus_src)[:, 1]
            r_log_vsoft_tgt = lr.predict_proba(X_fus_tgt)[:, 1]
        else:
            r_log_vsoft_src = (u_src + dom_src + v_src) / 3.0
            r_log_vsoft_tgt = (u_tgt + dom_tgt + v_tgt) / 3.0

        r_eq_vsoft_src = (u_src + dom_src + v_src) / 3.0
        r_eq_vsoft_tgt = (u_tgt + dom_tgt + v_tgt) / 3.0
        r_w_vsoft_tgt = 0.4 * u_tgt + 0.4 * dom_tgt + 0.2 * v_tgt

        candidates = {
            "A1_U_only": u_tgt,
            "A2_D_only": dom_tgt,
            "A3_V_orig": v_orig_tgt,
            "A7_orig_U_D_V": r_orig_tgt,
            "A9_V_soft_only": v_tgt,
            "A10_fixed_U_D_V_soft": r_w_vsoft_tgt,
            "A11_equal_U_D_V_soft": r_eq_vsoft_tgt,
            "A12_logistic_U_D_V_soft": r_log_vsoft_tgt,
        }
        for cname, score in candidates.items():
            aurc = compute_aurc(err_tgt, score)
            sd = float(np.std(score))
            iqr = float(np.quantile(score, 0.75) - np.quantile(score, 0.25))
            auroc = float(roc_auc_score(err_tgt, score)) if len(np.unique(err_tgt)) >= 2 and sd > 0 else 0.5
            gap2_rows.append(
                {
                    "experiment": exp,
                    "seed": seed,
                    "method": cname,
                    "aurc": aurc,
                    "error_auroc": auroc,
                    "std": sd,
                    "iqr": iqr,
                    "collapsed": int(sd < 1e-8),
                }
            )

        # --- Phase 4: Selective Policies (80% & 95% source-calibrated coverage) ---
        base_recall = float(((y_tgt_true == 1) & (y_tgt_pred == 1)).sum() / max(1, (y_tgt_true == 1).sum()))
        r_orig_src = np.asarray(d_src["R"], dtype=np.float64)

        for cov_target in (0.80, 0.95):
            tau_orig = float(np.quantile(r_orig_src, cov_target))
            tau_vsoft = float(np.quantile(r_log_vsoft_src, cov_target))
            # Class-conditional thresholds on source validation
            src_n = r_log_vsoft_src[y_src_pred == 0]
            src_a = r_log_vsoft_src[y_src_pred == 1]
            tau_n = float(np.quantile(src_n, cov_target)) if len(src_n) > 0 else tau_vsoft
            tau_a = float(np.quantile(src_a, cov_target)) if len(src_a) > 0 else tau_vsoft

            policies = {
                "P1_automatic": np.ones(len(y_tgt_true), dtype=bool),
                "P3_orig_QACS": r_orig_tgt <= tau_orig,
                "P5_logistic_V_soft": r_log_vsoft_tgt <= tau_vsoft,
                "P6_class_cond_V_soft": class_conditional_accept(r_log_vsoft_tgt, y_tgt_pred, tau_n, tau_a),
            }
            for pname, mask in policies.items():
                m = evaluate_selective_mask(y_tgt_true, y_tgt_pred, mask)
                gap3_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "target_coverage": cov_target,
                        "policy": pname,
                        "base_recall": base_recall,
                        "auto_recall_loss": base_recall - m["auto_recall"],
                        **m,
                    }
                )

    shap_df = pd.DataFrame(shap_rows)
    shap_df.to_csv(UNIFIED / "gap5" / "path_dependent_shap_18runs.csv", index=False)

    g2_df = pd.DataFrame(gap2_rows)
    g2_df.to_csv(UNIFIED / "gap2" / "v_soft_ablation_18runs.csv", index=False)

    # Gap 2 paired stats vs best single signal (A1/A2/A3)
    singles = g2_df[g2_df["method"].isin(["A1_U_only", "A2_D_only", "A3_V_orig"])]
    best = singles.groupby(["experiment", "seed"], as_index=False)["aurc"].min().rename(columns={"aurc": "best_single"})
    stat_rows = []
    for cname in ["A7_orig_U_D_V", "A10_fixed_U_D_V_soft", "A11_equal_U_D_V_soft", "A12_logistic_U_D_V_soft"]:
        sub = g2_df[g2_df["method"] == cname].merge(best, on=["experiment", "seed"])
        stat_rows.append(paired_comparison(sub["best_single"], sub["aurc"], f"best_single_minus_{cname}"))
    apply_holm_to_results(stat_rows).to_csv(UNIFIED / "gap2" / "v_soft_stats.csv", index=False)

    g3_df = pd.DataFrame(gap3_rows)
    g3_df.to_csv(UNIFIED / "gap3" / "selective_v_soft_18runs.csv", index=False)

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print("Gap 5 max path-dependent RMSE:", float(shap_df["additivity_rmse"].max()))
    print(g2_df.groupby("method")[["aurc", "collapsed", "error_auroc"]].mean().round(4).to_string())
    print(g3_df.groupby(["target_coverage", "policy"])[["coverage", "auto_recall", "accepted_fpr"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
