"""Step 1 — Gap 2 V3: 6-Direction Risk Fusion Ablations (A1-A7 + logistic_group)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))

from common_v3_loader import (  # noqa: E402
    holm_adjust,
    iter_all_18_bundles,
    snapshot_protected_files,
)
from src.defense.risk_fusion import calibrate_weights_and_tau, selective_risk_at_coverage  # noqa: E402
from src.defense.selective_gate import evaluate_selective  # noqa: E402

OUT_DIR = ROOT / "results/v3/gap2"
ABLATIONS = {
    "A1_U_only": (1, 0, 0),
    "A2_D_only": (0, 1, 0),
    "A3_V_only": (0, 0, 1),
    "A4_U_D": (1, 1, 0),
    "A5_U_V": (1, 0, 1),
    "A6_D_V": (0, 1, 1),
    "A7_U_D_V": (1, 1, 1),
}
COVERAGES = (0.5, 0.7, 0.8, 0.9)


def aurc_eaurc(scores: np.ndarray, errors: np.ndarray, elig: np.ndarray) -> tuple[float, float]:
    idx = np.flatnonzero(elig & np.isfinite(scores))
    if len(idx) == 0:
        return float("nan"), float("nan")
    order = idx[np.argsort(scores[idx], kind="mergesort")]
    s_err = errors[order].astype(np.float64)
    aurc = float((np.cumsum(s_err) / np.arange(1, len(s_err) + 1)).mean())
    o_err = np.sort(s_err)
    oracle = float((np.cumsum(o_err) / np.arange(1, len(o_err) + 1)).mean())
    return aurc, aurc - oracle


def group_weights(df: pd.DataFrame) -> np.ndarray:
    h = pd.util.hash_pandas_object(df.astype(np.float64).round(6), index=False).to_numpy(dtype=np.uint64)
    _, inv, counts = np.unique(h, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv].astype(np.float64)
    return w / w.mean()


def run_all() -> None:
    for sub in ("tables", "manifests"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    protected_before = snapshot_protected_files()

    ablation_rows = []
    aurc_rows = []

    for exp, src_name, tgt_name, seed, bundle, test in iter_all_18_bundles():
        t0 = time.perf_counter()
        system = bundle["system"]
        s_sel = bundle["s_val"]

        dec_sel = system.decide(s_sel.raw)
        dec_tgt = system.decide(test.raw)

        U_sel, D_sel, V_sel = dec_sel["U"], dec_sel["D"], dec_sel["V"]
        hard_sel = dec_sel["hard_invalid"].astype(bool)
        correct_sel = (dec_sel["label"] == s_sel.y)

        U_tgt, D_tgt, V_tgt = dec_tgt["U"], dec_tgt["D"], dec_tgt["V"]
        hard_tgt = dec_tgt["hard_invalid"].astype(bool)
        elig_tgt = (~hard_tgt) & np.isfinite(U_tgt) & np.isfinite(D_tgt) & np.isfinite(V_tgt)
        err_tgt = (dec_tgt["label"] != test.y).astype(np.float64)

        # Also fit group-balanced logistic fusion on source_selection only
        ok_sel = (~hard_sel) & np.isfinite(U_sel) & np.isfinite(D_sel) & np.isfinite(V_sel)
        gw = group_weights(s_sel.raw)
        lr = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        lr.fit(
            np.column_stack([U_sel[ok_sel], D_sel[ok_sel], V_sel[ok_sel]]),
            (~correct_sel[ok_sel]).astype(int),
            sample_weight=gw[ok_sel],
        )
        R_log_sel = np.full(len(U_sel), np.nan, dtype=np.float64)
        R_log_sel[ok_sel] = lr.predict_proba(np.column_stack([U_sel[ok_sel], D_sel[ok_sel], V_sel[ok_sel]]))[:, 1]
        R_log_tgt = np.full(len(U_tgt), np.nan, dtype=np.float64)
        R_log_tgt[elig_tgt] = lr.predict_proba(np.column_stack([U_tgt[elig_tgt], D_tgt[elig_tgt], V_tgt[elig_tgt]]))[:, 1]

        arms = {}
        for name, mask in ABLATIONS.items():
            cal = calibrate_weights_and_tau(
                U_sel, D_sel, V_sel, hard_sel, correct_sel, s_sel,
                target_coverage=0.8, step=0.1, active=mask,
            )
            w = cal["weights"]
            arms[name] = (w[0] * U_sel + w[1] * D_sel + w[2] * V_sel, w[0] * U_tgt + w[1] * D_tgt + w[2] * V_tgt)
        arms["logistic_group"] = (R_log_sel, R_log_tgt)

        for arm_name, (R_s, R_t) in arms.items():
            aurc, eaurc = aurc_eaurc(R_t, err_tgt, elig_tgt)
            aurc_rows.append({
                "experiment": exp, "source": src_name, "target": tgt_name, "seed": seed,
                "ablation": arm_name, "aurc": aurc, "eaurc": eaurc,
            })
            for cov in COVERAGES:
                # Mode 1: Source-calibrated tau
                tau_src = float(np.quantile(R_s[~hard_sel & np.isfinite(R_s)], cov))
                m_src = evaluate_selective(test.y, dec_tgt["p"], R_t, hard_tgt, tau=tau_src, threshold=system.cfg.threshold)
                ablation_rows.append({
                    "experiment": exp, "source": src_name, "target": tgt_name, "seed": seed,
                    "ablation": arm_name, "mode": "source_calibrated_coverage", "target_coverage": cov,
                    **{k: m_src[k] for k in ("coverage", "selective_risk", "fpr_accepted", "attack_recall_accepted")},
                })

                # Mode 2: Matched fixed-coverage ranking
                n_k = int(len(test.y) * cov)
                pool = np.flatnonzero(elig_tgt & np.isfinite(R_t))
                if len(pool) >= n_k and n_k > 0:
                    ord_idx = pool[np.argsort(R_t[pool], kind="mergesort")[:n_k]]
                    mask_m = np.zeros(len(test.y), dtype=bool)
                    mask_m[ord_idx] = True
                    ya, pa = test.y[mask_m], dec_tgt["label"][mask_m]
                    risk_m = float((pa != ya).mean())
                    fpr_m = float(((ya == 0) & (pa == 1)).sum() / max((ya == 0).sum(), 1))
                    rec_m = float(((ya == 1) & (pa == 1)).sum() / max((ya == 1).sum(), 1))
                    cov_m = float(mask_m.mean())
                else:
                    risk_m, fpr_m, rec_m, cov_m = float("nan"), float("nan"), float("nan"), float("nan")
                ablation_rows.append({
                    "experiment": exp, "source": src_name, "target": tgt_name, "seed": seed,
                    "ablation": arm_name, "mode": "matched_fixed_coverage", "target_coverage": cov,
                    "coverage": cov_m, "selective_risk": risk_m, "fpr_accepted": fpr_m, "attack_recall_accepted": rec_m,
                })

                # Mode 3: Unlabeled target-quantile
                tau_u = float(np.quantile(R_t[elig_tgt], cov))
                m_u = evaluate_selective(test.y, dec_tgt["p"], R_t, hard_tgt, tau=tau_u, threshold=system.cfg.threshold)
                ablation_rows.append({
                    "experiment": exp, "source": src_name, "target": tgt_name, "seed": seed,
                    "ablation": arm_name, "mode": "unlabeled_target_quantile", "target_coverage": cov,
                    **{k: m_u[k] for k in ("coverage", "selective_risk", "fpr_accepted", "attack_recall_accepted")},
                })

        print(f"Gap 2 V3 {exp} seed={seed} done in {time.perf_counter()-t0:.1f}s", flush=True)

    ab_df = pd.DataFrame(ablation_rows)
    aurc_df = pd.DataFrame(aurc_rows)
    ab_df.to_csv(OUT_DIR / "tables/ablation_6dir.csv", index=False)
    aurc_df.to_csv(OUT_DIR / "tables/aurc_6dir.csv", index=False)

    # H2 statistical tests across the 6 direction means (and 18 runs exploratory)
    h2_rows = []
    for mode in ("source_calibrated_coverage", "matched_fixed_coverage", "unlabeled_target_quantile"):
        sub = ab_df[(ab_df["mode"] == mode) & (ab_df["target_coverage"] == 0.8)]
        dir_piv = sub.groupby(["experiment", "ablation"])["selective_risk"].mean().unstack("ablation")
        run_piv = sub.pivot(index=["experiment", "seed"], columns="ablation", values="selective_risk")
        for cand in ("A7_U_D_V", "logistic_group"):
            for base in ("A1_U_only", "A2_D_only"):
                diff_d = (dir_piv[base] - dir_piv[cand]).dropna()
                w_d, p_d = stats.wilcoxon(diff_d, alternative="greater") if (diff_d != 0).any() else (0.0, 1.0)
                h2_rows.append({
                    "level": "direction_means_6pairs", "mode": mode, "candidate": cand, "baseline": base,
                    "n": int(len(diff_d)), "mean_risk_reduction": float(diff_d.mean()), "p_raw": float(p_d),
                })
                diff_r = (run_piv[base] - run_piv[cand]).dropna()
                w_r, p_r = stats.wilcoxon(diff_r, alternative="greater") if (diff_r != 0).any() else (0.0, 1.0)
                h2_rows.append({
                    "level": "run_level_18runs", "mode": mode, "candidate": cand, "baseline": base,
                    "n": int(len(diff_r)), "mean_risk_reduction": float(diff_r.mean()), "p_raw": float(p_r),
                })

    # AURC contrasts across 6 directions
    aurc_dir = aurc_df.groupby(["experiment", "ablation"])["aurc"].mean().unstack("ablation")
    for cand in ("A7_U_D_V", "logistic_group"):
        for base in ("A1_U_only", "A2_D_only"):
            diff_a = (aurc_dir[base] - aurc_dir[cand]).dropna()
            w_a, p_a = stats.wilcoxon(diff_a, alternative="greater") if (diff_a != 0).any() else (0.0, 1.0)
            h2_rows.append({
                "level": "direction_means_6pairs", "mode": "full_curve_aurc", "candidate": cand, "baseline": base,
                "n": int(len(diff_a)), "mean_risk_reduction": float(diff_a.mean()), "p_raw": float(p_a),
            })

    h2_df = pd.DataFrame(h2_rows)
    h2_df["p_holm"] = holm_adjust(h2_df["p_raw"].to_numpy())
    h2_df["significant_0_05"] = h2_df["p_holm"] < 0.05
    h2_df.to_csv(OUT_DIR / "tables/h2_statistical_results.csv", index=False)

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files modified!"
    (OUT_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 2 V3 (18 runs) complete!", flush=True)


if __name__ == "__main__":
    run_all()
