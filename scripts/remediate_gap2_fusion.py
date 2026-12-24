"""Phase 1: Gap 2 Remediation — OOF Platt/Isotonic Calibration + Simplex Convex Fusion."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.risk_fusion import aurc
from src.evaluation.remaining_gap_gate import evaluate_gap2, load_remaining_gap_config
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance

OUT = ROOT / "results" / "tables" / "remediated_gaps_v2"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    """Project AURC with seeded random tie-breaking, so constant signals gain nothing from row order."""
    return aurc(np.asarray(errors) == 0, risk)


def collapsed_signals(signals: np.ndarray, names: list[str]) -> list[str]:
    """Names of signals that are constant and therefore cannot rank any row."""
    return [name for j, name in enumerate(names) if np.ptp(signals[:, j]) < 1e-8]


def fit_oof_calibrators(
    signals: np.ndarray,
    y_err: np.ndarray,
    seed: int,
    n_splits: int = 5,
) -> tuple[np.ndarray, list[str], list]:
    """Fit 5-fold OOF Platt vs Isotonic per signal; choose by validation Brier score."""
    n, m = signals.shape
    oof_probs = np.zeros((n, m), dtype=np.float64)
    chosen_types: list[str] = []
    final_cals = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for j in range(m):
        z = signals[:, j]
        if len(np.unique(y_err)) < 2 or np.std(z) < 1e-12:
            oof_probs[:, j] = np.full(n, float(np.mean(y_err)), dtype=np.float64)
            chosen_types.append("constant")
            final_cals.append(("constant", float(np.mean(y_err))))
            continue

        oof_platt = np.zeros(n, dtype=np.float64)
        oof_iso = np.zeros(n, dtype=np.float64)
        for tr_i, va_i in skf.split(z.reshape(-1, 1), y_err):
            pl = LogisticRegression(C=1.0, max_iter=200).fit(z[tr_i].reshape(-1, 1), y_err[tr_i])
            oof_platt[va_i] = pl.predict_proba(z[va_i].reshape(-1, 1))[:, 1]
            iso = IsotonicRegression(out_of_bounds="clip").fit(z[tr_i], y_err[tr_i])
            oof_iso[va_i] = np.clip(iso.predict(z[va_i]), 1e-6, 1.0 - 1e-6)

        brier_platt = brier_score_loss(y_err, oof_platt)
        brier_iso = brier_score_loss(y_err, oof_iso)
        if brier_platt <= brier_iso:
            oof_probs[:, j] = oof_platt
            chosen_types.append("platt")
            final_cals.append(("platt", LogisticRegression(C=1.0, max_iter=200).fit(z.reshape(-1, 1), y_err)))
        else:
            oof_probs[:, j] = oof_iso
            chosen_types.append("isotonic")
            final_cals.append(("isotonic", IsotonicRegression(out_of_bounds="clip").fit(z, y_err)))

    return oof_probs, chosen_types, final_cals


def apply_calibrators(signals: np.ndarray, final_cals: list) -> np.ndarray:
    n, m = signals.shape
    out = np.zeros((n, m), dtype=np.float64)
    for j, (kind, obj) in enumerate(final_cals):
        z = signals[:, j]
        if kind == "constant":
            out[:, j] = float(obj)
        elif kind == "platt":
            out[:, j] = np.clip(obj.predict_proba(z.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
        else:
            out[:, j] = np.clip(obj.predict(z), 1e-6, 1.0 - 1e-6)
    return out


def solve_simplex_weights(
    probs: np.ndarray,
    y_err: np.ndarray,
    objective: str = "nll",
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Solve convex simplex optimization: w >= 0, sum(w) == 1."""
    m = probs.shape[1]
    if len(np.unique(y_err)) < 2:
        return np.ones(m, dtype=np.float64) / m

    def loss_fn(w: np.ndarray) -> float:
        p = np.clip(probs @ w, 1e-7, 1.0 - 1e-7)
        if objective == "brier":
            val = float(np.mean((p - y_err) ** 2))
        else:
            val = float(-np.mean(y_err * np.log(p) + (1.0 - y_err) * np.log(1.0 - p)))
        return val + l2_reg * float(np.sum(w ** 2))

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0)] * m
    res = minimize(loss_fn, x0=np.ones(m) / m, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.maximum(res.x, 0.0)
    s = float(np.sum(w))
    return w / s if s > 0 else np.ones(m) / m


def confidence_weighted_blend(probs: np.ndarray, w: np.ndarray, gamma: float) -> np.ndarray:
    if gamma == 0.0:
        return np.clip(probs @ w, 1e-7, 1.0 - 1e-7)
    margins = np.abs(probs - 0.5) * 2.0 + 1e-4
    dyn_w = w[None, :] * (margins ** gamma)
    dyn_w = dyn_w / np.sum(dyn_w, axis=1, keepdims=True)
    return np.clip(np.sum(probs * dyn_w, axis=1), 1e-7, 1.0 - 1e-7)


def fuse_signals(sig_va: np.ndarray, err_va: np.ndarray, sig_te: np.ndarray, seed: int) -> dict:
    """Fit calibration, weights and the fallback rule on source validation; score target signals."""
    # OOF Calibration + Simplex Optimization
    oof_va, cal_types, cals = fit_oof_calibrators(sig_va, err_va, seed=seed)
    cal_te = apply_calibrators(sig_te, cals)

    w_nll = solve_simplex_weights(oof_va, err_va, objective="nll")
    w_brier = solve_simplex_weights(oof_va, err_va, objective="brier")

    # Confidence-aware gamma selection strictly on OOF validation NLL
    best_gamma, best_nll = 0.0, float("inf")
    for g in (0.0, 0.5, 1.0, 2.0, 3.0):
        p_g = confidence_weighted_blend(oof_va, w_nll, g)
        val = float(log_loss(err_va, p_g, labels=[0, 1])) if len(np.unique(err_va)) >= 2 else 0.0
        if val < best_nll:
            best_nll, best_gamma = val, float(g)

    # Regularized OOF stacking
    if len(np.unique(err_va)) >= 2:
        stacker = LogisticRegression(C=0.5, max_iter=200).fit(oof_va, err_va)
        p_stack_va = stacker.predict_proba(oof_va)[:, 1]
        p_stack_te = stacker.predict_proba(cal_te)[:, 1]
    else:
        p_stack_va = oof_va @ w_nll
        p_stack_te = cal_te @ w_nll

    # Best single signal on OOF validation AURC (dominance reference)
    single_aurc_va = [compute_aurc(err_va, sig_va[:, j]) for j in range(3)]
    best_single_idx = int(np.argmin(single_aurc_va))

    cand_va = {
        "static_nll": oof_va @ w_nll,
        "static_brier": oof_va @ w_brier,
        "conf_dynamic": confidence_weighted_blend(oof_va, w_nll, best_gamma),
        "oof_stacking": p_stack_va,
    }
    cand_te = {
        "static_nll": cal_te @ w_nll,
        "static_brier": cal_te @ w_brier,
        "conf_dynamic": confidence_weighted_blend(cal_te, w_nll, best_gamma),
        "oof_stacking": p_stack_te,
    }

    # Dominance gate on source validation: fall back to best single signal if no combinator beats it
    best_comb_name = min(cand_va, key=lambda k: compute_aurc(err_va, cand_va[k]))
    best_comb_va_aurc = compute_aurc(err_va, cand_va[best_comb_name])
    fallback = best_comb_va_aurc > single_aurc_va[best_single_idx]
    final_te = sig_te[:, best_single_idx] if fallback else cand_te[best_comb_name]

    return dict(
        cal_types=cal_types, w_nll=w_nll, w_brier=w_brier, best_gamma=best_gamma,
        best_single_idx=best_single_idx, cand_te=cand_te, best_comb_name=best_comb_name,
        fallback=fallback, final_te=final_te,
    )


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    weight_rows = []
    collin_rows = []
    gate_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        prov = provenance(exp, seed, bundle)
        system = bundle["system"]
        s_val = bundle["s_val"]
        d_va = system.decide(s_val.raw)
        d_te = system.decide(test.raw)

        sig_va = np.column_stack([d_va["U"], d_va["D"], d_va["V"]]).astype(np.float64)
        sig_te = np.column_stack([d_te["U"], d_te["D"], d_te["V"]]).astype(np.float64)
        err_va = (np.asarray(d_va["label"], dtype=int) != np.asarray(s_val.y, dtype=int)).astype(int)
        err_te = (np.asarray(d_te["label"], dtype=int) != np.asarray(test.y, dtype=int)).astype(int)

        # Collinearity diagnostics
        names = ["U", "D", "V"]
        for i in range(3):
            for j in range(i + 1, 3):
                rho, pval = spearmanr(sig_va[:, i], sig_va[:, j])
                collin_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "pair": f"{names[i]}_vs_{names[j]}",
                        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
                        "p_value": float(pval) if np.isfinite(pval) else 1.0,
                        "std_i": float(np.std(sig_va[:, i])),
                        "std_j": float(np.std(sig_va[:, j])),
                    }
                )

        fused = fuse_signals(sig_va, err_va, sig_te, seed)
        cal_types, w_nll, w_brier = fused["cal_types"], fused["w_nll"], fused["w_brier"]
        best_gamma, best_single_idx = fused["best_gamma"], fused["best_single_idx"]
        cand_te, best_comb_name = fused["cand_te"], fused["best_comb_name"]
        fallback, final_te = fused["fallback"], fused["final_te"]

        weight_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "cal_U": cal_types[0],
                "cal_D": cal_types[1],
                "cal_V": cal_types[2],
                "w_U_nll": float(w_nll[0]),
                "w_D_nll": float(w_nll[1]),
                "w_V_nll": float(w_nll[2]),
                "w_U_brier": float(w_brier[0]),
                "w_D_brier": float(w_brier[1]),
                "w_V_brier": float(w_brier[2]),
                "best_gamma": best_gamma,
                "best_single_signal": names[best_single_idx],
                "selected_combinator": "FALLBACK_TO_BEST_SINGLE" if fallback else best_comb_name,
                "fallback_triggered": fallback,
                "source_collapsed_signals": ",".join(collapsed_signals(sig_va, names)),
                "target_collapsed_signals": ",".join(collapsed_signals(sig_te, names)),
            }
        )

        aurc_u = compute_aurc(err_te, sig_te[:, 0])
        aurc_d = compute_aurc(err_te, sig_te[:, 1])
        aurc_v = compute_aurc(err_te, sig_te[:, 2])
        aurc_ctrl = min(aurc_u, aurc_d, aurc_v)
        aurc_final = compute_aurc(err_te, final_te)

        summary_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "aurc_U": aurc_u,
                "aurc_D": aurc_d,
                "aurc_V": aurc_v,
                "aurc_best_single": aurc_ctrl,
                "aurc_static_nll": compute_aurc(err_te, cand_te["static_nll"]),
                "aurc_static_brier": compute_aurc(err_te, cand_te["static_brier"]),
                "aurc_conf_dynamic": compute_aurc(err_te, cand_te["conf_dynamic"]),
                "aurc_oof_stacking": compute_aurc(err_te, cand_te["oof_stacking"]),
                "aurc_final_gated": aurc_final,
                "rel_gain_vs_best_single_pct": (aurc_ctrl - aurc_final) / max(1e-12, aurc_ctrl) * 100.0,
                "fallback_triggered": fallback,
            }
        )

        for m_name, sc in [
            ("A1_U_only", sig_te[:, 0]),
            ("A2_D_only", sig_te[:, 1]),
            ("A3_V_only", sig_te[:, 2]),
            ("A7_U_D_V", final_te),
        ]:
            gate_rows.append(
                {
                    "experiment": exp,
                    "seed": seed,
                    "method": m_name,
                    "aurc": compute_aurc(err_te, sc),
                    "collapse": bool(np.std(sc) < 1e-8),
                    **prov,
                }
            )

    pd.DataFrame(summary_rows).to_csv(OUT / "gap2_v2_summary.csv", index=False)
    pd.DataFrame(weight_rows).to_csv(OUT / "gap2_v2_weights.csv", index=False)
    pd.DataFrame(collin_rows).to_csv(OUT / "gap2_v2_collinearity.csv", index=False)

    reg_cfg = load_remaining_gap_config()["gap2"]
    gate_res = evaluate_gap2(
        pd.DataFrame(gate_rows),
        {**reg_cfg, "required_methods": ["A1_U_only", "A2_D_only", "A3_V_only", "A7_U_D_V"]},
    )
    gate_res["fallback_count"] = int(pd.DataFrame(weight_rows)["fallback_triggered"].sum())
    wdf = pd.DataFrame(weight_rows)
    gate_res["target_collapse_runs"] = {
        n: int(wdf["target_collapsed_signals"].str.split(",").apply(lambda v: n in v).sum()) for n in ("U", "D", "V")
    }
    gate_res["three_signals_active"] = not any(gate_res["target_collapse_runs"].values())
    if not gate_res["three_signals_active"] and gate_res["status"] == "filled":
        gate_res["status"] = "not_filled"
        gate_res["reason"] = "a constant signal cannot support a three-signal claim"
    gate_res["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT / "gap2_v2_gate.json").write_text(json.dumps(gate_res, indent=2), encoding="utf-8")
    print("[Gap2-v2]", json.dumps(gate_res, indent=2))


if __name__ == "__main__":
    main()
