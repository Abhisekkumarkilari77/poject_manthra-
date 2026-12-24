"""Phase 2: Gap 3 Remediation — Oracle Separation, Clopper-Pearson/Wilson CIs, NP Umbrella & LTT."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.joint_risk.feasibility_certificate import compute_feasibility_certificate
from src.defense.selective_policies import evaluate_selective_mask
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance

OUT = ROOT / "results" / "tables" / "remediated_gaps_v2"


def clopper_pearson_interval(x: int, n: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return (two_sided_lower, two_sided_upper, one_sided_lower)."""
    if n <= 0:
        return 0.0, 1.0, 0.0
    lo2 = 0.0 if x == 0 else float(beta.ppf(alpha / 2.0, x, n - x + 1))
    hi2 = 1.0 if x == n else float(beta.ppf(1.0 - alpha / 2.0, x + 1, n - x))
    lo1 = 0.0 if x == 0 else float(beta.ppf(alpha, x, n - x + 1))
    return lo2, hi2, lo1


def wilson_interval(x: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval without continuity correction."""
    if n <= 0:
        return 0.0, 1.0
    p = x / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def np_umbrella_threshold(scores_neg: np.ndarray, alpha: float, delta: float = 0.05) -> tuple[float, str]:
    """Neyman-Pearson umbrella threshold on negative/controlled class scores."""
    m = len(scores_neg)
    min_m = math.ceil(math.log(delta) / math.log(1.0 - alpha)) if alpha > 0 else m + 1
    if m < min_m:
        return float("inf"), "NP_SAMPLE_SIZE_INSUFFICIENT"
    s_sorted = np.sort(scores_neg)
    # Order statistic k* (1-indexed)
    for k in range(1, m + 1):
        p_tail = float(beta.cdf(1.0 - alpha, k, m - k + 1)) if k <= m else 0.0
        # beta.cdf(1-alpha, k, m-k+1) equals P(Bin(m, 1-alpha) >= k)
        if p_tail <= delta:
            return float(s_sorted[k - 1]), "OK"
    return float(s_sorted[-1]), "NP_MAX_ORDER_STAT"


def ltt_calibrate_threshold(
    risk_cal: np.ndarray,
    loss_cal: np.ndarray,
    alpha: float,
    delta: float = 0.05,
) -> tuple[float, bool]:
    """Return the most permissive threshold whose accepted loss is certified <= alpha.

    Pass only the rows the rate is defined on (benign rows for accepted FPR). The Hoeffding
    radius uses the accepted count, with a Bonferroni correction over the threshold grid.
    """
    risk = np.asarray(risk_cal, dtype=np.float64)
    loss = np.asarray(loss_cal, dtype=np.float64)
    if len(risk) == 0:
        return float("-inf"), False
    grid = np.unique(np.quantile(risk, np.linspace(0.05, 1.0, 40)))
    log_term = math.log(len(grid) / delta)
    for lam in grid[::-1]:
        mask = risk <= lam
        n_acc = int(mask.sum())
        if n_acc and float(loss[mask].mean()) + math.sqrt(log_term / (2.0 * n_acc)) <= alpha:
            return float(lam), True
    return float("-inf"), False


def operating_status(oracle_feasible: bool, certified: bool, coverage: float, accepted_fpr: float,
                     target_coverage: float, fpr_cap: float) -> str:
    """Classify the coverage and accepted-FPR limits only. Recall is judged separately."""
    if not oracle_feasible:
        return "ORACLE_INFEASIBLE"
    if not certified:
        return "SOURCE_NOT_CERTIFIED"
    if coverage >= target_coverage and accepted_fpr <= fpr_cap:
        return "LIMITS_MET"
    return "TARGET_LIMITS_MISSED"


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    op_rows = []
    feas_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        prov = provenance(exp, seed, bundle)
        system = bundle["system"]
        s_cal = bundle["s_cal"]
        d_cal = system.decide(s_cal.raw)
        d_te = system.decide(test.raw)

        y_cal = np.asarray(s_cal.y, dtype=int)
        yp_cal = np.asarray(d_cal["label"], dtype=int)
        r_cal = np.asarray(d_cal["D"], dtype=np.float64)

        y_te = np.asarray(test.y, dtype=int)
        yp_te = np.asarray(d_te["label"], dtype=int)
        r_te = np.asarray(d_te["D"], dtype=np.float64)

        for cov_t, fpr_cap in [(0.80, 0.10), (0.95, 0.15)]:
            cert = compute_feasibility_certificate(y_te, yp_te, cov_t, fpr_cap)
            # Accepted FPR is a rate over benign rows, so calibrate on source benign rows only
            benign = y_cal == 0
            tau_ltt, ltt_ok = ltt_calibrate_threshold(
                r_cal[benign], (yp_cal[benign] == 1).astype(float), alpha=fpr_cap, delta=0.05
            )

            # NP umbrella check on source calibration false-positive candidate scores
            neg_cal_scores = r_cal[(yp_cal == 1) & (y_cal == 0)]
            tau_np, np_status = np_umbrella_threshold(neg_cal_scores, alpha=fpr_cap, delta=0.05)

            mask = r_te <= tau_ltt
            m = evaluate_selective_mask(y_te, yp_te, mask)
            acc_tp = int(((y_te == 1) & (yp_te == 1) & mask).sum())
            tot_pos = int((y_te == 1).sum())
            acc_fp = int(((y_te == 0) & (yp_te == 1) & mask).sum())
            acc_neg = int(((y_te == 0) & mask).sum())

            cp_rec_lo2, cp_rec_hi2, cp_rec_lo1 = clopper_pearson_interval(acc_tp, tot_pos, alpha=0.05)
            w_rec_lo, w_rec_hi = wilson_interval(acc_tp, tot_pos)
            cp_fpr_lo2, cp_fpr_hi2, _ = clopper_pearson_interval(acc_fp, acc_neg, alpha=0.05)
            w_fpr_lo, w_fpr_hi = wilson_interval(acc_fp, acc_neg)

            status = operating_status(
                cert["oracle_feasible"], ltt_ok, m["coverage"], m["accepted_fpr"], cov_t, fpr_cap
            )
            base_recall = float(((y_te == 1) & (yp_te == 1)).sum()) / max(1, tot_pos)

            op_rows.append(
                {
                    "experiment": exp,
                    "seed": seed,
                    "target_coverage": cov_t,
                    "fpr_cap": fpr_cap,
                    "status": status,
                    "oracle_feasible": cert["oracle_feasible"],
                    "blocking_constraint": cert["blocking_constraint"],
                    "tau_ltt": tau_ltt,
                    "ltt_feasible": ltt_ok,
                    "np_status": np_status,
                    "coverage": m["coverage"],
                    "accepted_fpr": m["accepted_fpr"],
                    "auto_recall": m["auto_recall"],
                    "auto_recall_loss": base_recall - m["auto_recall"],
                    "accepts_nearly_all": bool(m["coverage"] >= 0.999),
                    "cp_recall_lo2": cp_rec_lo2,
                    "cp_recall_hi2": cp_rec_hi2,
                    "cp_recall_lo1": cp_rec_lo1,
                    "wilson_recall_lo": w_rec_lo,
                    "wilson_recall_hi": w_rec_hi,
                    "cp_width": cp_rec_hi2 - cp_rec_lo2,
                    "wilson_width": w_rec_hi - w_rec_lo,
                    "cp_fpr_hi2": cp_fpr_hi2,
                    "wilson_fpr_hi": w_fpr_hi,
                    "run_id": prov["run_id"],
                }
            )
            feas_rows.append({"experiment": exp, "seed": seed, "status": status, **cert})

    df_op = pd.DataFrame(op_rows)
    df_op.to_csv(OUT / "gap3_v2_operating_points.csv", index=False)
    pd.DataFrame(feas_rows).to_csv(OUT / "gap3_v2_feasibility_breakdown.csv", index=False)

    gate_summary = {
        "gap": 3,
        "total_checks": int(len(df_op)),
        "status": "not_filled",
        "scope": "Coverage and accepted-FPR limits only. The registered accepted-recall gain is not tested here.",
        "limits_met_count": int((df_op["status"] == "LIMITS_MET").sum()),
        "limits_met_by_accepting_nearly_all": int(
            ((df_op["status"] == "LIMITS_MET") & df_op["accepts_nearly_all"]).sum()
        ),
        "oracle_infeasible_count": int((df_op["status"] == "ORACLE_INFEASIBLE").sum()),
        "source_not_certified_count": int((df_op["status"] == "SOURCE_NOT_CERTIFIED").sum()),
        "target_limits_missed_count": int((df_op["status"] == "TARGET_LIMITS_MISSED").sum()),
        "by_target": {
            str(cov): df_op[df_op["target_coverage"] == cov]["status"].value_counts().to_dict()
            for cov in (0.80, 0.95)
        },
        "mean_cp_vs_wilson_width_diff": float((df_op["cp_width"] - df_op["wilson_width"]).mean()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "gap3_v2_gate.json").write_text(json.dumps(gate_summary, indent=2), encoding="utf-8")
    print("[Gap3-v2]", json.dumps(gate_summary, indent=2))


if __name__ == "__main__":
    main()
