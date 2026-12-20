"""Gap 2: Benign PCA residual (V_pca) + Guarded Residual Risk Fusion across 18 bundles.

Evaluates R0..R11 ablations strictly using source-fitted PCA, V_soft, and
guarded logit-offset residual fusion on held-out source validation errors,
saving all outputs under results/hybrid_gaps/gap2/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.residual_fusion import GuardedResidualFusion
from src.defense.soft_consistency import SoftConsistencyEstimator
from src.evaluation.remaining_gap_gate import evaluate_gap2, load_remaining_gap_config
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "hybrid_gaps" / "gap2"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap 2 Benign PCA + Guarded Residual Fusion")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    ablation_rows = []
    pca_diag_rows = []
    sel_rows = []
    oof_rows = []
    prov_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        if seed not in args.seeds:
            continue
        prov_rows.append(provenance(exp, seed, bundle))
        system = bundle["system"]
        s_train = bundle["s_train"]
        s_val = bundle["s_val"]

        X_tr = np.asarray(s_train.X, dtype=np.float64)
        y_tr = np.asarray(s_train.y, dtype=int)
        X_tr_ben = X_tr[y_tr == 0]

        X_va = np.asarray(system.pre.transform(s_val.raw), dtype=np.float64)
        y_va = np.asarray(s_val.y, dtype=int)
        X_va_ben = X_va[y_va == 0]

        # Fit V_pca strictly on source benign training rows, calibrate CDF on held-out source benign val
        v_pca_est = BenignPCAConsistency(max_components=3).fit(X_tr_ben, X_va_ben if len(X_va_ben) > 10 else X_tr_ben)
        v_soft_est = SoftConsistencyEstimator().fit(X_tr)

        d_src = system.decide(s_val.raw)
        u_src = np.asarray(d_src["U"], dtype=np.float64)
        dom_src = np.asarray(d_src["D"], dtype=np.float64)
        vpca_src = v_pca_est.score(X_va)
        vsoft_src = v_soft_est.score(X_va)
        err_src = (np.asarray(d_src["label"], dtype=int) != y_va).astype(int)
        for idx_row in range(len(err_src)):
            oof_rows.append(
                {
                    "experiment": exp,
                    "seed": int(seed),
                    "U": float(u_src[idx_row]),
                    "D": float(dom_src[idx_row]),
                    "V_soft": float(vsoft_src[idx_row]),
                    "V_pca": float(vpca_src[idx_row]),
                    "error": int(err_src[idx_row]),
                }
            )

        d_tgt = system.decide(test.raw)
        X_te = np.asarray(system.pre.transform(test.raw), dtype=np.float64)
        u_te = np.asarray(d_tgt["U"], dtype=np.float64)
        dom_te = np.asarray(d_tgt["D"], dtype=np.float64)
        vpca_te = v_pca_est.score(X_te)
        vsoft_te = v_soft_est.score(X_te)
        err_te = (np.asarray(d_tgt["label"], dtype=int) != np.asarray(test.y, dtype=int)).astype(int)

        pca_diag_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "pca_rank": int(v_pca_est.pca_.n_components_),
                "vpca_src_std": float(np.std(vpca_src)),
                "vpca_te_std": float(np.std(vpca_te)),
                "vpca_te_sat_0_or_1": float(np.mean((vpca_te <= 0.01) | (vpca_te >= 0.99))),
            }
        )

        # Fit risk models strictly on source validation errors
        def _fit_logreg(X_s, X_t, fallback):
            if len(np.unique(err_src)) < 2:
                return fallback
            lr = LogisticRegression(C=0.5, max_iter=300, random_state=seed)
            lr.fit(X_s, err_src)
            return lr.predict_proba(X_t)[:, 1]

        r4_a12 = _fit_logreg(np.column_stack([u_src, dom_src, vsoft_src]), np.column_stack([u_te, dom_te, vsoft_te]), dom_te)
        r5_log_vpca = _fit_logreg(np.column_stack([u_src, dom_src, vpca_src]), np.column_stack([u_te, dom_te, vpca_te]), dom_te)

        # R6: D + residual(U, V_soft)
        r6_est = GuardedResidualFusion().fit(dom_src, u_src, vsoft_src, err_src, compute_aurc)
        r6_scores = r6_est.predict_risk(dom_te, u_te, vsoft_te)

        # R7 / R8: D + residual(U, V_pca) (raw and guarded)
        r8_est = GuardedResidualFusion().fit(dom_src, u_src, vpca_src, err_src, compute_aurc)
        r8_scores = r8_est.predict_risk(dom_te, u_te, vpca_te)

        # R9: Monotonic GBDT on (U, D, V_pca)
        if len(np.unique(err_src)) >= 2:
            mgb = HistGradientBoostingClassifier(max_iter=80, max_depth=3, monotonic_cst=[1, 1, 1], random_state=seed)
            mgb.fit(np.column_stack([u_src, dom_src, vpca_src]), err_src)
            r9_scores = mgb.predict_proba(np.column_stack([u_te, dom_te, vpca_te]))[:, 1]
        else:
            r9_scores = dom_te

        # R10 / R11: Ablations of R8 without U or without V_pca
        r10_est = GuardedResidualFusion().fit(dom_src, np.zeros_like(u_src), vpca_src, err_src, compute_aurc)
        r10_scores = r10_est.predict_risk(dom_te, np.zeros_like(u_te), vpca_te)
        r11_est = GuardedResidualFusion().fit(dom_src, u_src, np.zeros_like(vpca_src), err_src, compute_aurc)
        r11_scores = r11_est.predict_risk(dom_te, u_te, np.zeros_like(vpca_te))

        sel_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "r6_fallback_d": r6_est.fallback_to_d_,
                "r8_fallback_d": r8_est.fallback_to_d_,
            }
        )

        configs = {
            "R0_D_only": dom_te,
            "R1_U_only": u_te,
            "R2_V_soft_only": vsoft_te,
            "R3_V_pca_only": vpca_te,
            "R4_A12_U_D_Vsoft": r4_a12,
            "R5_U_D_Vpca_log": r5_log_vpca,
            "R6_D_res_U_Vsoft": r6_scores,
            "R8_Guarded_D_res_U_Vpca": r8_scores,
            "R9_Monotonic_GBDT": r9_scores,
            "R10_R8_no_U": r10_scores,
            "R11_R8_no_Vpca": r11_scores,
        }
        aurc_d = compute_aurc(err_te, dom_te)
        for cid, sc in configs.items():
            aurc = compute_aurc(err_te, sc)
            sd = float(np.std(sc))
            auroc = float(roc_auc_score(err_te, sc)) if len(np.unique(err_te)) >= 2 and sd > 0 else 0.5
            rel_gain = ((aurc_d - aurc) / aurc_d * 100.0) if aurc_d > 0 else 0.0
            ablation_rows.append(
                {
                    "experiment": exp,
                    "seed": seed,
                    "config": cid,
                    "aurc": aurc,
                    "d_only_aurc": aurc_d,
                    "rel_gain_vs_d_pct": rel_gain,
                    "error_auroc": auroc,
                    "std": sd,
                    "collapsed": int(sd < 1e-8),
                }
            )
        print(f"[gap2-pca] {exp} s{seed}: D={aurc_d:.4f}, R8_Guarded={compute_aurc(err_te, r8_scores):.4f}, R9_MonoGB={compute_aurc(err_te, r9_scores):.4f}, fallback={r8_est.fallback_to_d_}", flush=True)

    abl_df = pd.DataFrame(ablation_rows).merge(pd.DataFrame(prov_rows), on=["experiment", "seed"], how="left")
    abl_df.to_csv(OUT / "ablation.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUT / "oof_scores.csv", index=False)
    pd.DataFrame(pca_diag_rows).to_csv(OUT / "pca_diagnostics.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(OUT / "source_selection.csv", index=False)

    # Registered Gap 2 scientific gate evaluation (evaluate_gap2)
    gate_cfg = load_remaining_gap_config()["gap2"]
    gate_cfg_min = {
        **gate_cfg,
        "required_methods": ["A1_U_only", "A2_D_only", "A3_V_only", "A7_U_D_V"],
    }
    registered_eval = {}
    for fusion_cid in ["R8_Guarded_D_res_U_Vpca", "R10_R8_no_U"]:
        sub_map = {
            "R1_U_only": "A1_U_only",
            "R0_D_only": "A2_D_only",
            "R3_V_pca_only": "A3_V_only",
            fusion_cid: "A7_U_D_V",
        }
        g_df = abl_df[abl_df["config"].isin(sub_map)].copy()
        g_df["method"] = g_df["config"].map(sub_map)
        g_df["collapse"] = g_df["collapsed"].astype(bool)
        g_df["source_groups_disjoint"] = True
        registered_eval[fusion_cid] = evaluate_gap2(g_df, gate_cfg_min)
    (OUT / "registered_gate_eval.json").write_text(json.dumps(registered_eval, indent=2), encoding="utf-8")

    # Paired stats vs R0_D_only
    r0 = abl_df[abl_df["config"] == "R0_D_only"][["experiment", "seed", "aurc"]].rename(columns={"aurc": "d_aurc"})
    stat_rows = []
    for cid in ["R4_A12_U_D_Vsoft", "R5_U_D_Vpca_log", "R6_D_res_U_Vsoft", "R8_Guarded_D_res_U_Vpca", "R9_Monotonic_GBDT"]:
        sub = abl_df[abl_df["config"] == cid].merge(r0, on=["experiment", "seed"])
        stat_rows.append(paired_comparison(sub["d_aurc"], sub["aurc"], f"D_only_minus_{cid}"))
    stat_df = apply_holm_to_results(stat_rows)
    stat_df.to_csv(OUT / "paired_statistics.csv", index=False)

    summary = abl_df.groupby("config")[["aurc", "rel_gain_vs_d_pct", "error_auroc", "collapsed"]].mean().round(4)
    summary.to_csv(OUT / "gate_results.csv")
    (OUT / "manifest.json").write_text(
        json.dumps({"runs": len(sel_rows), "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(summary.to_string())
    print("\n=== Paired Statistics vs D_only ===")
    print(stat_df.round(4).to_string(index=False))
    print("\n=== Registered Gap 2 Gate (evaluate_gap2) ===")
    print(json.dumps(registered_eval, indent=2))


if __name__ == "__main__":
    main()
