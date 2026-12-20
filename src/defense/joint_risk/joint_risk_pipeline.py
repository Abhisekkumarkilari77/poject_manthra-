"""JCRS Unified Pipeline for a single frozen bundle (J00..J17)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.defense.conformal_pareto_policy import apply_conformal_pareto_policy
from src.defense.conformal_sets import SplitConformalSelector
from src.defense.joint_risk.adaptive_risk_gate import AdaptiveRiskGate
from src.defense.joint_risk.conditional_risk_heads import ConditionalRiskEstimator
from src.defense.joint_risk.conformal_risk_control import ConformalRiskController
from src.defense.joint_risk.exact_pareto import optimize_exact_pareto
from src.defense.joint_risk.feasibility_certificate import compute_feasibility_certificate
from src.defense.joint_risk.multiview_consistency import MultiViewConsistencyEngine
from src.defense.joint_risk.specialist_verifier import SpecialistVerifier
from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.residual_fusion import GuardedResidualFusion
from src.defense.selective_policies import evaluate_selective_mask


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def _build_meta_features(
    u: np.ndarray,
    d: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    yp: np.ndarray,
    extended: bool = True,
) -> np.ndarray:
    if not extended:
        return np.column_stack([u, d, v])
    margin = np.abs(p - 0.5) * 2.0
    return np.column_stack([u, d, v, p, margin, yp.astype(np.float64)])


def run_jcrs_for_bundle(
    exp: str,
    seed: int,
    bundle: dict,
    test,
    coverages: list[float],
    fpr_limits: list[float],
    cfg: dict,
) -> dict:
    """Execute full JCRS-V1 (J1..J6) on one frozen bundle without target leakage."""
    system = bundle["system"]
    s_train = bundle["s_train"]
    s_cal = bundle["s_cal"]
    s_val = bundle["s_val"]

    X_tr = np.asarray(s_train.X, dtype=np.float64)
    y_tr = np.asarray(s_train.y, dtype=int)
    X_tr_ben = X_tr[y_tr == 0]

    X_ca = np.asarray(system.pre.transform(s_cal.raw), dtype=np.float64)
    y_ca = np.asarray(s_cal.y, dtype=int)
    X_ca_ben = X_ca[y_ca == 0]

    X_va = np.asarray(system.pre.transform(s_val.raw), dtype=np.float64)
    y_va = np.asarray(s_val.y, dtype=int)

    X_te = np.asarray(system.pre.transform(test.raw), dtype=np.float64)
    y_te = np.asarray(test.y, dtype=int)

    # J1: Multi-View Consistency Engine (fit strictly on source benign)
    mv_cfg = cfg["gap2"]["multiview"]
    mv = MultiViewConsistencyEngine(
        pca_max_components=mv_cfg["pca_max_components"],
        ae_hidden_dim=mv_cfg["ae_hidden_dim"],
        ae_noise_std=mv_cfg["ae_noise_std"],
        iforest_estimators=mv_cfg["iforest_estimators"],
        noise_perturb_std=mv_cfg["noise_perturb_std"],
        random_state=seed,
    ).fit(X_tr_ben, X_ca_ben, clf=system.clf)

    # Also keep simple PCA consistency for R10 baseline comparison
    vpca = BenignPCAConsistency(max_components=mv_cfg["pca_max_components"]).fit(X_tr_ben, X_ca_ben)

    # Source validation & calibration decisions
    d_ca = system.decide(s_cal.raw)
    u_ca = np.asarray(d_ca["U"], dtype=np.float64)
    dom_ca = np.asarray(d_ca["D"], dtype=np.float64)
    p_ca = np.asarray(d_ca["p"], dtype=np.float64)
    yp_ca = np.asarray(d_ca["label"], dtype=int)

    d_va = system.decide(s_val.raw)
    u_va = np.asarray(d_va["U"], dtype=np.float64)
    dom_va = np.asarray(d_va["D"], dtype=np.float64)
    p_va = np.asarray(d_va["p"], dtype=np.float64)
    yp_va = np.asarray(d_va["label"], dtype=int)
    err_va = (yp_va != y_va).astype(int)

    # Learn J1 simplex weights strictly on s_val
    mv.fit_weights(X_va, err_va, compute_aurc)
    vstar_ca = mv.score(X_ca)
    vstar_va = mv.score(X_va)
    vpca_va = vpca.score(X_va)

    # Source groups for GroupDRO: (predicted_class * 2 + true_class_or_coarse_bin)
    # Using predicted class + quantile bin of D on source validation
    d_bins_va = np.digitize(dom_va, np.quantile(dom_va, [0.33, 0.67]))
    groups_va = yp_va * 3 + d_bins_va

    # Target decisions (never used for fitting/selection)
    d_te = system.decide(test.raw)
    u_te = np.asarray(d_te["U"], dtype=np.float64)
    dom_te = np.asarray(d_te["D"], dtype=np.float64)
    p_te = np.asarray(d_te["p"], dtype=np.float64)
    yp_te = np.asarray(d_te["label"], dtype=int)
    err_te = (yp_te != y_te).astype(int)
    vstar_te = mv.score(X_te)
    vpca_te = vpca.score(X_te)

    # Identify best registered single signal on s_val (J00)
    single_va = {"U": u_va, "D": dom_va, "V_star": vstar_va, "V_pca": vpca_va}
    single_te = {"U": u_te, "D": dom_te, "V_star": vstar_te, "V_pca": vpca_te}
    best_single_name = min(single_va, key=lambda k: compute_aurc(err_va, single_va[k]))
    r_best_single_va = single_va[best_single_name]
    r_best_single_te = single_te[best_single_name]

    # Existing R8 & R10 baselines
    r8_est = GuardedResidualFusion().fit(dom_va, u_va, vpca_va, err_va, compute_aurc)
    r8_te = r8_est.predict_risk(dom_te, u_te, vpca_te)
    r10_est = GuardedResidualFusion().fit(dom_va, np.zeros_like(u_va), vpca_va, err_va, compute_aurc)
    r10_te = r10_est.predict_risk(dom_te, np.zeros_like(u_te), vpca_te)

    # J2 + J3 + J4: Fit ConditionalRiskEstimator variants strictly on s_val via 3-fold OOF
    rk_cfg = cfg["gap2"]["ranking"]
    dro_cfg = cfg["gap2"]["group_dro"]

    def _fit_cond_oof(use_vstar: bool, use_ranking: bool, use_dro: bool, extended: bool):
        v_s = vstar_va if use_vstar else vpca_va
        v_t = vstar_te if use_vstar else vpca_te
        X_m_va = _build_meta_features(u_va, dom_va, v_s, p_va, yp_va, extended=extended)
        X_m_ca = _build_meta_features(u_ca, dom_ca, vstar_ca if use_vstar else vpca.score(X_ca), p_ca, yp_ca, extended=extended)
        X_m_te = _build_meta_features(u_te, dom_te, v_t, p_te, yp_te, extended=extended)

        # Out-of-fold predictions on s_val for AdaptiveRiskGate without leakage
        oof_cond = np.zeros(len(err_va), dtype=np.float64)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        if len(np.unique(err_va)) >= 2 and min(np.bincount(err_va)) >= 3:
            for tr_i, va_i in skf.split(X_m_va, err_va):
                est_f = ConditionalRiskEstimator(
                    use_ranking=use_ranking,
                    use_group_dro=use_dro,
                    lambda_bce=rk_cfg["lambda_bce"],
                    lambda_rank=rk_cfg["lambda_rank"],
                    lambda_cal=rk_cfg["lambda_cal"],
                    lambda_reg=rk_cfg["lambda_reg"],
                    eta=dro_cfg["eta"],
                    random_state=seed,
                ).fit(X_m_va[tr_i], yp_va[tr_i], y_va[tr_i], groups_va[tr_i])
                oof_cond[va_i] = est_f.predict_conditional_risk(X_m_va[va_i], yp_va[va_i])
        else:
            oof_cond = r_best_single_va.copy()

        est_full = ConditionalRiskEstimator(
            use_ranking=use_ranking,
            use_group_dro=use_dro,
            lambda_bce=rk_cfg["lambda_bce"],
            lambda_rank=rk_cfg["lambda_rank"],
            lambda_cal=rk_cfg["lambda_cal"],
            lambda_reg=rk_cfg["lambda_reg"],
            eta=dro_cfg["eta"],
            random_state=seed,
        ).fit(X_m_va, yp_va, y_va, groups_va)

        gate = AdaptiveRiskGate().fit(r_best_single_va, oof_cond, err_va, compute_aurc)
        r_te_raw = est_full.predict_conditional_risk(X_m_te, yp_te)
        r_te_gated = gate.predict(r_best_single_te, r_te_raw)
        return {
            "est": est_full,
            "gate": gate,
            "oof_va": gate.predict(r_best_single_va, oof_cond),
            "r_ca_fn": est_full.predict_fn_risk(X_m_ca),
            "r_ca_fp": est_full.predict_fp_risk(X_m_ca),
            "r_va_fn": est_full.predict_fn_risk(X_m_va),
            "r_va_fp": est_full.predict_fp_risk(X_m_va),
            "r_te_fn": est_full.predict_fn_risk(X_m_te),
            "r_te_fp": est_full.predict_fp_risk(X_m_te),
            "r_te_raw": r_te_raw,
            "r_te_gated": r_te_gated,
        }

    m_j05 = _fit_cond_oof(use_vstar=False, use_ranking=False, use_dro=False, extended=True)
    m_j06 = _fit_cond_oof(use_vstar=False, use_ranking=True, use_dro=False, extended=False)
    m_j07 = _fit_cond_oof(use_vstar=False, use_ranking=False, use_dro=True, extended=False)
    m_j12 = _fit_cond_oof(use_vstar=True, use_ranking=True, use_dro=True, extended=True)
    m_j12_3sig = _fit_cond_oof(use_vstar=True, use_ranking=True, use_dro=True, extended=False)

    # Gap 2 ablation scores on target
    gap2_scores = {
        "J00_Best_Single": r_best_single_te,
        "J01_D_only": dom_te,
        "J02_R8_Guarded": r8_te,
        "J03_R10_D_PCA": r10_te,
        "J04_Multiview_Vstar": vstar_te,
        "J05_Cond_Heads": m_j05["r_te_gated"],
        "J06_Pairwise_Rank": m_j06["r_te_gated"],
        "J07_GroupDRO": m_j07["r_te_gated"],
        "J12_JCRS_3Sig": m_j12_3sig["r_te_gated"],
        "J17_JCRS_Full": m_j12["r_te_gated"],
        "U_only": u_te,
        "V_pca_only": vpca_te,
    }
    aurc_d = compute_aurc(err_te, dom_te)
    aurc_best_single = compute_aurc(err_te, min([u_te, dom_te, vpca_te], key=lambda s: compute_aurc(err_te, s)))

    gap2_rows = []
    for cid, sc in gap2_scores.items():
        aurc_val = compute_aurc(err_te, sc)
        sd = float(np.std(sc))
        auroc = float(roc_auc_score(err_te, sc)) if len(np.unique(err_te)) >= 2 and sd > 0 else 0.5
        gap2_rows.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "config": cid,
                "aurc": aurc_val,
                "d_only_aurc": aurc_d,
                "best_single_aurc": aurc_best_single,
                "rel_gain_vs_d_pct": ((aurc_d - aurc_val) / aurc_d * 100.0) if aurc_d > 0 else 0.0,
                "rel_gain_vs_best_single_pct": ((aurc_best_single - aurc_val) / aurc_best_single * 100.0) if aurc_best_single > 0 else 0.0,
                "error_auroc": auroc,
                "std": sd,
                "collapsed": int(sd < 1e-8),
            }
        )

    # J5 + J6: Conformal Risk Control & Exact Pareto Policy on s_cal -> s_val -> test
    conf_ctrl = ConformalRiskController(
        alpha_0=cfg["gap3"]["conformal_alpha"],
        alpha_1=cfg["gap3"]["conformal_alpha"],
    ).fit(m_j12["r_ca_fn"], m_j12["r_ca_fp"], yp_ca, y_ca)
    elig_va = conf_ctrl.eligibility_mask(m_j12["r_va_fn"], m_j12["r_va_fp"], yp_va)
    elig_te = conf_ctrl.eligibility_mask(m_j12["r_te_fn"], m_j12["r_te_fp"], yp_te)

    split_conf = SplitConformalSelector(
        alpha_0=cfg["gap3"]["conformal_alpha"],
        alpha_1=cfg["gap3"]["conformal_alpha"],
    ).fit(p_ca, y_ca)
    _ = split_conf.predict_sets(p_te, yp_te)

    # Optional Secondary Specialist Verifier (J16) trained on hard source OOF rows
    sv_cfg = cfg["gap3"]["specialist_verifier"]
    hard_mask_va = (err_va == 1) | (~elig_va)
    verifier = SpecialistVerifier(
        n_estimators=sv_cfg["n_estimators"],
        max_depth=sv_cfg["max_depth"],
        random_state=seed,
    ).fit(X_va, y_va, hard_mask_va)

    r_jcrs_va = m_j12["oof_va"]
    r_jcrs_te = m_j12["r_te_gated"]
    base_recall = float(((y_te == 1) & (yp_te == 1)).sum() / max(1, (y_te == 1).sum()))
    total_attacks = int((y_te == 1).sum())

    gap3_rows = []
    feasibility_rows = []
    frozen_policies = []
    for cov_t, cap in zip(coverages, fpr_limits):
        cert = compute_feasibility_certificate(y_te, yp_te, cov_t, cap)
        feasibility_rows.append({"experiment": exp, "seed": int(seed), **cert})

        par_d = optimize_exact_pareto(dom_va, y_va, yp_va, np.ones(len(y_va), dtype=bool), min_coverage=cov_t, max_fpr=cap)
        par_jcrs = optimize_exact_pareto(r_jcrs_va, y_va, yp_va, np.ones(len(y_va), dtype=bool), min_coverage=cov_t, max_fpr=cap)
        par_hyb = optimize_exact_pareto(r_jcrs_va, y_va, yp_va, elig_va, min_coverage=cov_t, max_fpr=cap)

        for pname, pinfo in [("J14_Exact_Pareto", par_jcrs), ("J15_Conformal_Pareto", par_hyb)]:
            frozen_policies.append(
                {
                    "experiment": exp,
                    "seed": int(seed),
                    "target_coverage": float(cov_t),
                    "policy": pname,
                    "tau_0": float(pinfo["tau_0"]),
                    "tau_1": float(pinfo["tau_1"]),
                    "feasible": bool(pinfo["feasible"]),
                    "reason": pinfo.get("reason", "ok"),
                }
            )

        mask_d = apply_conformal_pareto_policy(dom_te, yp_te, par_d["tau_0"], par_d["tau_1"])
        mask_j13 = elig_te
        mask_j14 = apply_conformal_pareto_policy(r_jcrs_te, yp_te, par_jcrs["tau_0"], par_jcrs["tau_1"])
        mask_j15 = apply_conformal_pareto_policy(r_jcrs_te, yp_te, par_hyb["tau_0"], par_hyb["tau_1"], elig_te)
        yp_j16, mask_j16 = verifier.verify(X_te, yp_te, mask_j15)

        eval_items = [
            ("P1_automatic", np.ones(len(y_te), dtype=bool), yp_te, 1.0),
            ("P_D_Pareto", mask_d, yp_te, float(max(par_d["tau_0"], par_d["tau_1"]))),
            ("J13_Conformal_Risk", mask_j13, yp_te, float(max(conf_ctrl.tau_0_, conf_ctrl.tau_1_))),
            ("J14_Exact_Pareto", mask_j14, yp_te, float(max(par_jcrs["tau_0"], par_jcrs["tau_1"]))),
            ("J15_Conformal_Pareto", mask_j15, yp_te, float(max(par_hyb["tau_0"], par_hyb["tau_1"]))),
            ("J16_Specialist_Verifier", mask_j16, yp_j16, float(max(par_hyb["tau_0"], par_hyb["tau_1"]))),
        ]
        for pname, mask, yp_eval, thresh in eval_items:
            m = evaluate_selective_mask(y_te, yp_eval, mask)
            acc_tp = int(((y_te == 1) & (yp_eval == 1) & mask).sum())
            gap3_rows.append(
                {
                    "experiment": exp,
                    "seed": int(seed),
                    "target_coverage": float(cov_t),
                    "fpr_cap": float(cap),
                    "policy": pname,
                    "mode": "source_calibrated",
                    "source_threshold": thresh,
                    "accepted_tp": acc_tp,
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

    oof_export = [
        {
            "experiment": exp,
            "seed": int(seed),
            "U": float(u_va[i]),
            "D": float(dom_va[i]),
            "V_star": float(vstar_va[i]),
            "R_FN": float(m_j12["r_va_fn"][i]),
            "R_FP": float(m_j12["r_va_fp"][i]),
            "error": int(err_va[i]),
        }
        for i in range(len(err_va))
    ]

    return {
        "gap2_rows": gap2_rows,
        "gap3_rows": gap3_rows,
        "feasibility_rows": feasibility_rows,
        "frozen_policies": frozen_policies,
        "oof_rows": oof_export,
        "best_single_name": best_single_name,
        "gate_fallback": bool(m_j12["gate"].fallback_to_single_),
    }
