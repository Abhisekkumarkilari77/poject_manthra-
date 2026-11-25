"""Component ablation runner A1-A7 across coverage levels (Gap 2 & Phase 9)."""

import numpy as np
from src.defense.risk_fusion import calibrate_weights_and_tau, selective_risk_at_coverage
from src.defense.selective_gate import evaluate_selective
from src.utils.leakage import DataSplit

ABLATIONS = {
    "A1_U_only": (1, 0, 0),
    "A2_D_only": (0, 1, 0),
    "A3_V_only": (0, 0, 1),
    "A4_U_D": (1, 1, 0),
    "A5_U_V": (1, 0, 1),
    "A6_D_V": (0, 1, 1),
    "A7_U_D_V": (1, 1, 1),
}


def run_ablations(
    U_val: np.ndarray,
    D_val: np.ndarray,
    V_val: np.ndarray,
    hard_val: np.ndarray,
    correct_val: np.ndarray,
    s_val: DataSplit,
    y_tgt: np.ndarray,
    p_tgt: np.ndarray,
    U_tgt: np.ndarray,
    D_tgt: np.ndarray,
    V_tgt: np.ndarray,
    hard_tgt: np.ndarray,
    coverages: list[float] = (0.5, 0.7, 0.8, 0.9),
    target_cov_cal: float = 0.8,
    step: float = 0.1,
    threshold: float = 0.5,
) -> tuple[list[dict], dict]:
    """Calibrate A1-A7 on source_val and evaluate target at matched coverage points."""
    rows = []
    calibrated = {}
    correct_tgt = (np.asarray(p_tgt) >= threshold).astype(int) == np.asarray(y_tgt, dtype=int)

    for name, mask in ABLATIONS.items():
        cal = calibrate_weights_and_tau(
            U_val,
            D_val,
            V_val,
            hard_val,
            correct_val,
            s_val,
            target_coverage=target_cov_cal,
            step=step,
            active=mask,
        )
        calibrated[name] = cal
        w = cal["weights"]
        R_tgt = w[0] * U_tgt + w[1] * D_tgt + w[2] * V_tgt
        hard_eff = hard_tgt if mask[2] else np.zeros_like(hard_tgt, dtype=bool)

        # Evaluate at frozen source-calibrated tau
        res_frozen = evaluate_selective(
            y_tgt,
            p_tgt,
            R_tgt,
            hard_eff,
            cal["tau"],
            threshold=threshold,
        )
        rows.append(
            {
                "ablation": name,
                "wu": w[0],
                "wd": w[1],
                "wv": w[2],
                "mode": "frozen_tau",
                "target_coverage": float("nan"),
                **res_frozen,
            }
        )

        # Evaluate at matched coverage points for fair A1-A7 comparison
        for cov in coverages:
            _, tau_cov, _ = selective_risk_at_coverage(R_tgt, hard_eff, correct_tgt, cov)
            res_cov = evaluate_selective(
                y_tgt,
                p_tgt,
                R_tgt,
                hard_eff,
                tau_cov,
                threshold=threshold,
            )
            rows.append(
                {
                    "ablation": name,
                    "wu": w[0],
                    "wd": w[1],
                    "wv": w[2],
                    "mode": "matched_coverage",
                    "target_coverage": cov,
                    **res_cov,
                }
            )
    return rows, calibrated
