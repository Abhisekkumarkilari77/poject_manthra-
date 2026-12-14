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
    masks: dict | None = None,
) -> tuple[list[dict], dict]:
    """Calibrate A1-A7 and coverage cutoffs on source_val, then evaluate target."""
    rows = []
    calibrated = {}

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
        # Ablate the soft V score only. Every gate rejects hard-invalid rows.

        # Evaluate at frozen source-calibrated tau
        res_frozen = evaluate_selective(
            y_tgt,
            p_tgt,
            R_tgt,
            hard_tgt,
            cal["tau"], masks=masks, mask_id=f"{name}_frozen",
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

        # Freeze coverage thresholds on source validation before target evaluation.
        for cov in coverages:
            _, tau_cov, source_coverage = selective_risk_at_coverage(
                w[0] * U_val + w[1] * D_val + w[2] * V_val,
                hard_val,
                correct_val,
                cov,
            )
            res_cov = evaluate_selective(
                y_tgt,
                p_tgt,
                R_tgt,
                hard_tgt,
                tau_cov, masks=masks, mask_id=f"{name}_{cov}",
                threshold=threshold,
            )
            rows.append(
                {
                    "ablation": name,
                    "wu": w[0],
                    "wd": w[1],
                    "wv": w[2],
                    "mode": "source_calibrated_coverage",
                    "target_coverage": cov,
                    "source_coverage": source_coverage,
                    "source_threshold": tau_cov,
                    **res_cov,
                }
            )
    return rows, calibrated
