"""Phases 2-6: Uniform NFStream F_UNIFORM_V1 Cross-Day Validation (CIC-IDS2017 Monday-Friday).

Explicitly records E1-E6 cross-dataset PCAP transfer as blocked (UNSW-NB15.zip truncated,
ToN-IoT PCAPs missing) while executing the full uniform-extractor pipeline across the
5 independent CIC-IDS2017 daily captures (Monday-Friday) under capture_split().
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.uniform_ground_truth import CIC_DAY_CSV_MAP, map_cic_day
from src.defense.conformal_pareto_policy import apply_conformal_pareto_policy
from src.defense.joint_risk.feasibility_certificate import compute_feasibility_certificate
from src.defense.pareto_optimizer import exact_pareto_search
from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.residual_fusion import GuardedResidualFusion
from src.defense.selective_policies import evaluate_selective_mask
from src.models.group_dro import GroupDROProtocolExperts
from src.models.protocol_experts import ProtocolExpertClassifier
from src.proposed.flows import UNIFORM, capture_split

OUT = ROOT / "results" / "uniform_resolution"


def _compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def _metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    rec = float(pred[y == 1].mean()) if (y == 1).any() else 0.0
    fpr = float(pred[y == 0].mean()) if (y == 0).any() else 0.0
    ba = 0.5 * (1.0 + rec - fpr)
    collapse = bool(pred.all() or (not pred.any()))
    return {
        "balanced_accuracy": ba,
        "attack_recall": rec,
        "fpr": fpr,
        "collapse": collapse,
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) >= 2 else 0.5,
        "gate_pass": bool(ba >= 0.65 and rec >= 0.65 and fpr <= 0.20 and not collapse),
    }


def _map_protocol_cat(proto_arr: np.ndarray) -> np.ndarray:
    return np.where(proto_arr == 6, 0, np.where(proto_arr == 17, 1, np.where(proto_arr == 1, 2, 3))).astype(int)


def main() -> None:
    t0 = time.perf_counter()
    labelled_zip = ROOT / "Data_sets" / "GeneratedLabelledFlows.zip"
    ext_dir = OUT / "extracted" / "cic"
    lab_dir = OUT / "labeled" / "cic"

    # Phase 2: Ground-truth mapping (Gate B)
    mapping_audit = []
    frames = []
    for cid in CIC_DAY_CSV_MAP:
        out_pq = lab_dir / f"{cid}_labeled.parquet"
        audit_json = lab_dir / f"{cid}_mapping.json"
        if out_pq.exists() and audit_json.exists():
            info = json.loads(audit_json.read_text(encoding="utf-8"))
            df_day = pd.read_parquet(out_pq)
        else:
            info = map_cic_day(
                cid,
                ext_dir / f"{cid}_features.parquet",
                ext_dir / f"{cid}_meta.parquet",
                labelled_zip,
                out_pq,
            )
            audit_json.write_text(json.dumps(info, indent=2), encoding="utf-8")
            df_day = pd.read_parquet(out_pq)
        mapping_audit.append(info)
        # Stratified downsample per day (max 30,000 rows/day) keeping all attacks where possible
        n_b = min(15000, int((df_day["label"] == 0).sum()))
        n_a = min(15000, int((df_day["label"] == 1).sum()))
        sub_b = df_day[df_day["label"] == 0].sample(n=n_b, random_state=42) if n_b > 0 else df_day.iloc[0:0]
        sub_a = df_day[df_day["label"] == 1].sample(n=n_a, random_state=42) if n_a > 0 else df_day.iloc[0:0]
        frames.append(pd.concat([sub_b, sub_a], ignore_index=True))
        print(f"[GateB] {cid}: matched={info['n_matched_unambiguous']:,}/{info['n_extracted']:,} ({info['coverage_pct']}%), benign={info['n_benign']:,}, attack={info['n_attack']:,}", flush=True)

    (OUT / "mapping_audit.json").write_text(json.dumps(mapping_audit, indent=2), encoding="utf-8")
    df_all = pd.concat(frames, ignore_index=True)

    # Phase 3-6: Capture-disjoint cross-day uniform evaluation (seeds 11, 22, 42)
    X_raw = df_all[UNIFORM].to_numpy(dtype=np.float64)
    X_log = np.log1p(np.maximum(X_raw, 0.0))
    proto_cat = _map_protocol_cat(df_all["protocol"].to_numpy(dtype=int))
    y_all = df_all["label"].to_numpy(dtype=int)
    groups_all = df_all["capture_id"].to_numpy()

    g1_rows, g2_rows, g3_rows, g4_rows, g5_rows, g6_rows = [], [], [], [], [], []
    for seed in (11, 22, 42):
        # Capture-disjoint split across Monday..Friday (note: Monday is Benign-only, so Monday goes to train!)
        # We ensure train includes Monday + 1 attack day, and cal/val/fval each get 1 attack day!
        attack_days = ["tuesday_workinghours", "wednesday_workinghours", "thursday_workinghours", "friday_workinghours"]
        rng = np.random.default_rng(seed)
        perm_days = list(rng.permutation(attack_days))
        tr_days = {"monday_workinghours", perm_days[0]}
        ca_days = {perm_days[1]}
        va_days = {perm_days[2]}
        fv_days = {perm_days[3]}

        tr = np.flatnonzero(np.isin(groups_all, list(tr_days)))
        ca = np.flatnonzero(np.isin(groups_all, list(ca_days)))
        va = np.flatnonzero(np.isin(groups_all, list(va_days)))
        fv = np.flatnonzero(np.isin(groups_all, list(fv_days)))
        assert set(groups_all[tr]).isdisjoint(groups_all[ca])
        assert set(groups_all[tr]).isdisjoint(groups_all[va])
        assert set(groups_all[tr]).isdisjoint(groups_all[fv])

        scaler = RobustScaler()
        X_tr = scaler.fit_transform(X_log[tr])
        X_ca = scaler.transform(X_log[ca])
        X_va = scaler.transform(X_log[va])
        X_fv = scaler.transform(X_log[fv])
        y_tr, y_ca, y_va, y_fv = y_all[tr], y_all[ca], y_all[va], y_all[fv]
        p_tr, p_ca, p_va, p_fv = proto_cat[tr], proto_cat[ca], proto_cat[va], proto_cat[fv]

        rf = RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced", random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        et = ExtraTreesClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=seed, n_jobs=-1).fit(X_tr, y_tr)
        hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=8, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
        pe = ProtocolExpertClassifier(random_state=seed, max_iter=60).fit(X_tr, y_tr, p_tr)
        gdro = GroupDROProtocolExperts(random_state=seed, rounds=3).fit(X_tr, y_tr, p_tr, groups_all[tr])

        cands = {"RF": (rf, False), "ET": (et, False), "HGB": (hgb, False), "ProtocolExperts": (pe, True), "GroupDRO": (gdro, True)}
        for cap in (0.05, 0.10):
            best_rank = (-1.0, -1.0)
            best_pack = None
            for mname, (mod, uses_p) in cands.items():
                raw_ca = (mod.predict_proba(X_ca, p_ca) if uses_p else mod.predict_proba(X_ca))[:, 1:2]
                raw_va = (mod.predict_proba(X_va, p_va) if uses_p else mod.predict_proba(X_va))[:, 1:2]
                cal = LogisticRegression(max_iter=200).fit(raw_ca, y_ca)
                p_va_s = cal.predict_proba(raw_va)[:, 1]
                fprs, recs, thrs = roc_curve(y_va, p_va_s, drop_intermediate=False)
                valid = np.flatnonzero(fprs <= cap)
                idx = valid[recs[valid].argmax()] if len(valid) > 0 else 0
                rank = (float(recs[idx]), float(-fprs[idx]))
                if rank > best_rank:
                    best_rank = rank
                    best_pack = (mname, mod, uses_p, cal, float(thrs[idx]), float(recs[idx]), float(fprs[idx]))

            mname, mod, uses_p, cal, thr, s_rec, s_fpr = best_pack
            raw_fv = (mod.predict_proba(X_fv, p_fv) if uses_p else mod.predict_proba(X_fv))[:, 1:2]
            p_fv_s = cal.predict_proba(raw_fv)[:, 1]
            res = _metrics(y_fv, p_fv_s, thr)
            g1_rows.append({"seed": seed, "heldout_day": perm_days[3], "source_fpr_cap": cap, "model": mname, "source_recall": s_rec, "source_fpr": s_fpr, **res})

        # RF + Platt for Gaps 2, 3, 4, 5, 6
        rf_cal = LogisticRegression(max_iter=200).fit(rf.predict_proba(X_ca)[:, 1:2], y_ca)
        p_va_rf = rf_cal.predict_proba(rf.predict_proba(X_va)[:, 1:2])[:, 1]
        p_fv_rf = rf_cal.predict_proba(rf.predict_proba(X_fv)[:, 1:2])[:, 1]
        yp_va = (p_va_rf >= 0.5).astype(int)
        yp_fv = (p_fv_rf >= 0.5).astype(int)
        err_va = (yp_va != y_va).astype(int)
        err_fv = (yp_fv != y_fv).astype(int)

        u_va = 1.0 - np.abs(2.0 * p_va_rf - 1.0)
        u_fv = 1.0 - np.abs(2.0 * p_fv_rf - 1.0)
        nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(X_tr[: min(8000, len(X_tr))])
        d_sort = np.sort(nn.kneighbors(X_va)[0].mean(axis=1))
        d_va = np.searchsorted(d_sort, nn.kneighbors(X_va)[0].mean(axis=1), side="right") / max(1, len(d_sort))
        d_fv = np.searchsorted(d_sort, nn.kneighbors(X_fv)[0].mean(axis=1), side="right") / max(1, len(d_sort))
        vpca = BenignPCAConsistency(max_components=6).fit(X_tr[y_tr == 0], X_va[y_va == 0])
        v_va, v_fv = vpca.score(X_va), vpca.score(X_fv)
        fus = GuardedResidualFusion().fit(d_va, u_va, v_va, err_va, _compute_aurc)
        r_va, r_fv = fus.predict_risk(d_va, u_va, v_va), fus.predict_risk(d_fv, u_fv, v_fv)

        g2_rows.append({
            "seed": seed, "heldout_day": perm_days[3],
            "aurc_u": _compute_aurc(err_fv, u_fv), "aurc_d": _compute_aurc(err_fv, d_fv),
            "aurc_vpca": _compute_aurc(err_fv, v_fv), "aurc_fusion": _compute_aurc(err_fv, r_fv),
        })

        for cov_t, cap in [(0.80, 0.10), (0.95, 0.15)]:
            cert = compute_feasibility_certificate(y_fv, yp_fv, cov_t, cap)
            par = exact_pareto_search(r_va, y_va, yp_va, np.ones(len(y_va), dtype=bool), min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)
            msk = apply_conformal_pareto_policy(r_fv, yp_fv, par["tau_0"], par["tau_1"])
            m = evaluate_selective_mask(y_fv, yp_fv, msk)
            g3_rows.append({"seed": seed, "heldout_day": perm_days[3], "target_coverage": cov_t, "fpr_cap": cap, "oracle_feasible": cert["oracle_feasible"], **m})

        # Gap 4 mild noise
        rng_n = np.random.default_rng(seed)
        p_fv_noisy = rf_cal.predict_proba(rf.predict_proba(X_fv + rng_n.normal(0.0, 0.02, size=X_fv.shape))[:, 1:2])[:, 1]
        mc, mn = _metrics(y_fv, p_fv_rf, 0.5), _metrics(y_fv, p_fv_noisy, 0.5)
        g4_rows.append({"seed": seed, "bal_acc_loss": mc["balanced_accuracy"] - mn["balanced_accuracy"], "recall_loss": mc["attack_recall"] - mn["attack_recall"], "fpr_inc": mn["fpr"] - mc["fpr"]})

        # Gap 5 + Gap 6
        idx_mix = np.concatenate([np.flatnonzero(y_fv == 0)[:250], np.flatnonzero(y_fv == 1)[:250]])
        X_mix, y_mix, yp_mix = X_fv[idx_mix].astype(np.float64), y_fv[idx_mix], yp_fv[idx_mix]
        ts0 = time.perf_counter()
        expl = shap.TreeExplainer(rf)
        sv_raw = expl.shap_values(X_mix)
        t_always = time.perf_counter() - ts0
        sv = sv_raw[:, :, 1] if isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3 else (sv_raw[1] if isinstance(sv_raw, list) else sv_raw)
        bv = float(expl.expected_value[1]) if hasattr(expl.expected_value, "__len__") else float(expl.expected_value)
        rmse = float(np.sqrt(np.mean((bv + sv.sum(axis=1) - rf.predict_proba(X_mix)[:, 1]) ** 2)))
        med_ben = np.median(X_tr[y_tr == 0], axis=0)
        X_del = X_mix.copy()
        top3 = np.argsort(-np.abs(sv), axis=1)[:, :3]
        for ri in range(len(X_mix)):
            X_del[ri, top3[ri]] = med_ben[top3[ri]]
        p_o = np.where(yp_mix == 1, rf_cal.predict_proba(rf.predict_proba(X_mix)[:, 1:2])[:, 1], 1.0 - rf_cal.predict_proba(rf.predict_proba(X_mix)[:, 1:2])[:, 1])
        p_d = np.where(yp_mix == 1, rf_cal.predict_proba(rf.predict_proba(X_del)[:, 1:2])[:, 1], 1.0 - rf_cal.predict_proba(rf.predict_proba(X_del)[:, 1:2])[:, 1])
        drops = p_o - p_d
        cm = yp_mix == y_mix
        sep = float(drops[cm].mean() - drops[~cm].mean()) if cm.any() and (~cm).any() else 0.0
        g5_rows.append({"seed": seed, "n_pairs": len(X_mix), "additivity_rmse": rmse, "correctness_separation": sep})

        flagged = r_fv[idx_mix] >= np.quantile(r_fv[idx_mix], 0.70)
        ts1 = time.perf_counter()
        if flagged.any():
            _ = expl.shap_values(X_mix[flagged])
        t_trig = time.perf_counter() - ts1
        g6_rows.append({"seed": seed, "saving_pct": (1.0 - t_trig / max(1e-9, t_always)) * 100.0})

    pd.DataFrame(g1_rows).to_csv(OUT / "cic_crossday_gap1.csv", index=False)
    pd.DataFrame(g2_rows).to_csv(OUT / "cic_crossday_gap2.csv", index=False)
    pd.DataFrame(g3_rows).to_csv(OUT / "cic_crossday_gap3.csv", index=False)
    pd.DataFrame(g4_rows).to_csv(OUT / "cic_crossday_gap4.csv", index=False)
    pd.DataFrame(g5_rows).to_csv(OUT / "cic_crossday_gap5.csv", index=False)
    pd.DataFrame(g6_rows).to_csv(OUT / "cic_crossday_gap6.csv", index=False)

    summary = {
        "scope": "CIC-IDS2017 5-day capture-disjoint uniform validation (E1-E6 cross-dataset PCAPs blocked: UNSW-NB15.zip truncated, ToN-IoT PCAPs missing)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gap1": {"passes": int(pd.DataFrame(g1_rows)["gate_pass"].sum()), "total": len(g1_rows), "mean_bal_acc": float(pd.DataFrame(g1_rows)["balanced_accuracy"].mean()), "mean_recall": float(pd.DataFrame(g1_rows)["attack_recall"].mean()), "mean_fpr": float(pd.DataFrame(g1_rows)["fpr"].mean())},
        "gap2": pd.DataFrame(g2_rows)[["aurc_u", "aurc_d", "aurc_vpca", "aurc_fusion"]].mean().to_dict(),
        "gap3": pd.DataFrame(g3_rows).groupby("target_coverage")[["coverage", "accepted_fpr", "auto_recall"]].mean().to_dict(),
        "gap4": pd.DataFrame(g4_rows)[["bal_acc_loss", "recall_loss", "fpr_inc"]].max().to_dict(),
        "gap5": {"max_rmse": float(pd.DataFrame(g5_rows)["additivity_rmse"].max()), "min_sep": float(pd.DataFrame(g5_rows)["correctness_separation"].min()), "sep_passes_005": int((pd.DataFrame(g5_rows)["correctness_separation"] >= 0.05).sum())},
        "gap6": {"mean_saving_pct": float(pd.DataFrame(g6_rows)["saving_pct"].mean())},
    }
    (OUT / "cic_crossday_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
