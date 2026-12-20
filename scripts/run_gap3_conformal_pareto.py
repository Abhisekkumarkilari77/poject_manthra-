"""Gap 3: Split Conformal + Exact Discrete Pareto Selective Prediction across 18 bundles."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.conformal_pareto_policy import apply_conformal_pareto_policy
from src.defense.conformal_sets import SplitConformalSelector
from src.defense.pareto_optimizer import exact_pareto_search
from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.selective_policies import evaluate_selective_mask
from src.evaluation.remaining_gap_gate import evaluate_gap3, load_remaining_gap_config
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "hybrid_gaps" / "gap3"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap 3 Split Conformal + Exact Pareto")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.80, 0.95])
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    fpr_caps = {0.80: 0.10, 0.95: 0.15}

    run_rows = []
    frontier_rows = []
    infeasible_log = []
    conformal_log = []
    frozen_policies = []
    prov_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        if seed not in args.seeds:
            continue
        prov_rows.append(provenance(exp, seed, bundle))
        system = bundle["system"]
        s_train = bundle["s_train"]
        s_cal = bundle["s_cal"]
        s_val = bundle["s_val"]

        # Fit Gap 2 Rank-2 Benign PCA & select w_d strictly on s_val
        X_tr = np.asarray(s_train.X, dtype=np.float64)
        y_tr = np.asarray(s_train.y, dtype=int)
        X_tr_ben = X_tr[y_tr == 0]
        X_va = np.asarray(system.pre.transform(s_val.raw), dtype=np.float64)
        y_va = np.asarray(s_val.y, dtype=int)
        X_va_ben = X_va[y_va == 0]
        vpca = BenignPCAConsistency(max_components=2).fit(X_tr_ben, X_va_ben if len(X_va_ben) > 10 else X_tr_ben)

        # Conformal calibration strictly on s_cal
        d_cal = system.decide(s_cal.raw)
        conf = SplitConformalSelector(alpha_0=0.10, alpha_1=0.10).fit(np.asarray(d_cal["p"], dtype=np.float64), np.asarray(s_cal.y, dtype=int))
        conformal_log.append({"experiment": exp, "seed": seed, "q_0": conf.q_0_, "q_1": conf.q_1_, "n_0": conf.n_0_, "n_1": conf.n_1_})

        # Policy selection strictly on s_val
        d_val = system.decide(s_val.raw)
        dom_val = np.asarray(d_val["D"], dtype=np.float64)
        vpca_val = vpca.score(X_va)
        yp_val = np.asarray(d_val["label"], dtype=int)
        err_val = (yp_val != y_va).astype(int)
        best_w, best_a = 0.5, float("inf")
        for w in np.linspace(0.1, 0.9, 9):
            a = compute_aurc(err_val, w * dom_val + (1.0 - w) * vpca_val)
            if a < best_a:
                best_a, best_w = a, float(w)
        r_i2_val = best_w * dom_val + (1.0 - best_w) * vpca_val
        conf_val = conf.predict_sets(np.asarray(d_val["p"], dtype=np.float64), yp_val)["singleton_agree"]

        # Target evaluation (target labels never used for fitting/thresholds)
        d_te = system.decide(test.raw)
        X_te = np.asarray(system.pre.transform(test.raw), dtype=np.float64)
        dom_te = np.asarray(d_te["D"], dtype=np.float64)
        vpca_te = vpca.score(X_te)
        r_i2_te = best_w * dom_te + (1.0 - best_w) * vpca_te
        yp_te = np.asarray(d_te["label"], dtype=int)
        y_te = np.asarray(test.y, dtype=int)
        conf_te_sets = conf.predict_sets(np.asarray(d_te["p"], dtype=np.float64), yp_te)
        conf_te = conf_te_sets["singleton_agree"]
        base_recall = float(((y_te == 1) & (yp_te == 1)).sum() / max(1, (y_te == 1).sum()))

        for cov_t in args.coverage:
            cap = fpr_caps.get(cov_t, 0.15)
            elig_all = np.ones(len(y_va), dtype=bool)
            par_d = exact_pareto_search(dom_val, y_va, yp_val, elig_all, min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)
            par_i2 = exact_pareto_search(r_i2_val, y_va, yp_val, elig_all, min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)
            par_hyb = exact_pareto_search(r_i2_val, y_va, yp_val, conf_val, min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)

            for pname, pinfo in [("D_Pareto", par_d), ("I2_Pareto", par_i2), ("Strict_Hybrid_3B_3A", par_hyb)]:
                frontier_rows.append({"experiment": exp, "seed": seed, "target_coverage": cov_t, "policy": pname, **pinfo})
                frozen_policies.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "target_coverage": cov_t,
                        "policy": pname,
                        "w_d": float(best_w),
                        "tau_0": float(pinfo["tau_0"]),
                        "tau_1": float(pinfo["tau_1"]),
                        "feasible": bool(pinfo["feasible"]),
                    }
                )
                if not pinfo["feasible"]:
                    infeasible_log.append({"experiment": exp, "seed": seed, "target_coverage": cov_t, "policy": pname, "reason": pinfo["reason"]})

            masks = {
                "P1_automatic": np.ones(len(y_te), dtype=bool),
                "P_D_Pareto": apply_conformal_pareto_policy(dom_te, yp_te, par_d["tau_0"], par_d["tau_1"]),
                "P_I2_Pareto": apply_conformal_pareto_policy(r_i2_te, yp_te, par_i2["tau_0"], par_i2["tau_1"]),
                "P_Conformal_only": conf_te,
                "P_Strict_Hybrid_3B_3A": apply_conformal_pareto_policy(r_i2_te, yp_te, par_hyb["tau_0"], par_hyb["tau_1"], conf_te),
            }
            policy_thresh = {
                "P1_automatic": 1.0,
                "P_D_Pareto": float(max(par_d["tau_0"], par_d["tau_1"])),
                "P_I2_Pareto": float(max(par_i2["tau_0"], par_i2["tau_1"])),
                "P_Conformal_only": float(max(conf.q_0_, conf.q_1_)),
                "P_Strict_Hybrid_3B_3A": float(max(par_hyb["tau_0"], par_hyb["tau_1"])),
            }
            total_attacks = int((y_te == 1).sum())
            for pname, mask in masks.items():
                m = evaluate_selective_mask(y_te, yp_te, mask)
                accepted_tp = int(((y_te == 1) & (yp_te == 1) & mask).sum())
                run_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "target_coverage": cov_t,
                        "fpr_cap": cap,
                        "policy": pname,
                        "mode": "source_calibrated",
                        "source_threshold": policy_thresh[pname],
                        "accepted_tp": accepted_tp,
                        "total_attacks": total_attacks,
                        "attack_recall_accepted": m["accepted_recall"],
                        "fpr_accepted": m["accepted_fpr"],
                        "base_recall": base_recall,
                        "auto_recall_loss": base_recall - m["auto_recall"],
                        "passes_fpr_cap": m["accepted_fpr"] <= cap,
                        "passes_zero_recall_loss": (base_recall - m["auto_recall"]) <= 1e-12,
                        **m,
                    }
                )
        print(f"[gap3-pareto] {exp} s{seed}: done", flush=True)

    df = pd.DataFrame(run_rows).merge(pd.DataFrame(prov_rows), on=["experiment", "seed"], how="left")
    df.to_csv(OUT / "per_run_metrics.csv", index=False)
    pd.DataFrame(frontier_rows).to_csv(OUT / "source_frontiers.csv", index=False)
    (OUT / "conformal_calibration.json").write_text(json.dumps(conformal_log, indent=2), encoding="utf-8")
    (OUT / "frozen_policies.json").write_text(json.dumps(frozen_policies, indent=2), encoding="utf-8")
    (OUT / "infeasibility.json").write_text(json.dumps(infeasible_log, indent=2), encoding="utf-8")

    # Registered Gap 3 scientific gate evaluation (evaluate_gap3)
    gate3_cfg = load_remaining_gap_config()["gap3"]
    registered_gate3 = {}
    auto_df = df[(df["policy"] == "P1_automatic") & (df["target_coverage"] == float(args.coverage[0]))].copy()
    auto_df["method"] = "rf_no_abstention"
    auto_df["target_coverage"] = 1.0
    for fusion_pname in ["P_I2_Pareto", "P_Strict_Hybrid_3B_3A"]:
        comp_df = df[df["policy"] == "P_D_Pareto"].copy()
        comp_df["method"] = "uncertainty_only"
        fus_df = df[df["policy"] == fusion_pname].copy()
        fus_df["method"] = "qacs_three_signal"
        g3_df = pd.concat([auto_df, comp_df, fus_df], ignore_index=True)
        registered_gate3[fusion_pname] = evaluate_gap3(g3_df, gate3_cfg)
    (OUT / "registered_gate_eval.json").write_text(json.dumps(registered_gate3, indent=2), encoding="utf-8")

    # Paired stats vs P1_automatic on accepted_fpr and auto_recall_loss
    stat_rows = []
    for cov_t in args.coverage:
        p1 = df[(df["target_coverage"] == cov_t) & (df["policy"] == "P1_automatic")][["experiment", "seed", "accepted_fpr"]].rename(columns={"accepted_fpr": "p1_fpr"})
        for pname in ["P_D_Pareto", "P_I2_Pareto", "P_Conformal_only", "P_Strict_Hybrid_3B_3A"]:
            sub = df[(df["target_coverage"] == cov_t) & (df["policy"] == pname)].merge(p1, on=["experiment", "seed"])
            stat_rows.append(paired_comparison(sub["p1_fpr"], sub["accepted_fpr"], f"cov{cov_t:.2f}_P1_minus_{pname}_fpr"))
    stat_df = apply_holm_to_results(stat_rows)
    stat_df.to_csv(OUT / "paired_statistics.csv", index=False)

    summary = df.groupby(["target_coverage", "policy"])[["coverage", "accepted_fpr", "auto_recall", "auto_recall_loss", "passes_fpr_cap", "passes_zero_recall_loss"]].mean().round(4)
    summary.to_csv(OUT / "gate_results.csv")
    (OUT / "manifest.json").write_text(json.dumps({"runs": len(conformal_log), "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(summary.to_string())
    print("\n=== Registered Gap 3 Gate (evaluate_gap3) ===")
    print(json.dumps(registered_gate3, indent=2))


if __name__ == "__main__":
    main()
