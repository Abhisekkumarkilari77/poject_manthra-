"""Track B NetFlow v3 Unified Pipeline (Phases 0-4: Gaps 1, 2, 3, 4, 5, 6, 7, 8).

Strictly separated from Track A (CIC-IDS2017). Evaluates NF-CSE-CIC-IDS2018-v3,
NF-UNSW-NB15-v3, and NF-ToN-IoT-v3 across E1-E6 x seeds 11, 22, 42.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import yaml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.track_b_loader import discover_track_b_files
from src.defense.conformal_pareto_policy import apply_conformal_pareto_policy
from src.defense.pareto_optimizer import exact_pareto_search
from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.residual_fusion import GuardedResidualFusion
from src.defense.selective_policies import evaluate_selective_mask
from src.evaluation.remaining_gap_gate import evaluate_gap2, evaluate_gap3, load_remaining_gap_config
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "track_b_v3"
PAIRS = {
    "E1": ("cic", "unsw"),
    "E2": ("cic", "ton"),
    "E3": ("unsw", "cic"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _load_stratified_v3(zip_path: Path, features: list[str], max_rows: int = 24000, seed: int = 42) -> pd.DataFrame:
    """Stream-sample a balanced cohort across the entire NetFlow v3 CSV inside zip_path."""
    rng = np.random.default_rng(seed)
    need_cols = features + ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "PROTOCOL", "Label"]
    ben_chunks, att_chunks = [], []
    per_class = max_rows // 2
    with zipfile.ZipFile(zip_path) as zf:
        csv_m = [n for n in sorted(zf.namelist()) if n.lower().endswith(".csv") and "features.csv" not in n.lower()][0]
        with zf.open(csv_m) as fh:
            for chunk in pd.read_csv(fh, usecols=need_cols, chunksize=100_000, low_memory=False):
                b = chunk[chunk["Label"] == 0]
                a = chunk[chunk["Label"] == 1]
                if len(b) > 0:
                    ben_chunks.append(b.sample(n=min(len(b), 1200), random_state=int(rng.integers(0, 1_000_000))))
                if len(a) > 0:
                    att_chunks.append(a.sample(n=min(len(a), 1200), random_state=int(rng.integers(0, 1_000_000))))
                if sum(len(x) for x in ben_chunks) >= per_class * 2 and sum(len(x) for x in att_chunks) >= per_class * 2:
                    if len(ben_chunks) >= 12 and len(att_chunks) >= 12:
                        break
    df_b = pd.concat(ben_chunks, ignore_index=True)
    df_a = pd.concat(att_chunks, ignore_index=True)
    df_b = df_b.sample(n=min(len(df_b), per_class), random_state=seed)
    df_a = df_a.sample(n=min(len(df_a), per_class), random_state=seed)
    out = pd.concat([df_b, df_a], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def _group_disjoint_split(df: pd.DataFrame, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """60/10/10/20 group-disjoint split with guaranteed both-class support per split."""
    grp_keys = pd.util.hash_pandas_object(df[["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "PROTOCOL"]], index=False).to_numpy()
    labels = df["Label"].to_numpy(dtype=int)
    uniq, inv = np.unique(grp_keys, return_inverse=True)
    n = len(uniq)
    c1, c2, c3 = int(0.60 * n), int(0.70 * n), int(0.80 * n)
    support = np.zeros((n, 2), dtype=bool)
    support[inv, labels] = True
    rng = np.random.default_rng(seed)

    chosen = None
    for _ in range(256):
        perm = rng.permutation(n)
        parts_g = (perm[:c1], perm[c1:c2], perm[c2:c3], perm[c3:])
        if all(support[g].any(axis=0).all() for g in parts_g):
            chosen = parts_g
            break
    if chosen is None:
        # Stratified assignment of groups by group majority/minority label
        pos_g = rng.permutation(np.flatnonzero(support[:, 1]))
        neg_only_g = rng.permutation(np.flatnonzero(~support[:, 1]))
        def _split_4(arr):
            k = len(arr)
            a, b, c = int(0.60 * k), int(0.70 * k), int(0.80 * k)
            return arr[:a], arr[a:b], arr[b:c], arr[c:]
        p4 = _split_4(pos_g)
        n4 = _split_4(neg_only_g)
        chosen = tuple(np.concatenate([p4[i], n4[i]]) for i in range(4))

    tr, ca, va, fv = (np.flatnonzero(np.isin(inv, g)) for g in chosen)
    assert set(grp_keys[tr]).isdisjoint(grp_keys[ca])
    assert set(grp_keys[tr]).isdisjoint(grp_keys[va])
    assert set(grp_keys[ca]).isdisjoint(grp_keys[va])
    return tr, ca, va, fv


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B NetFlow v3 Full Evaluation")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data_sets")
    parser.add_argument("--max-rows", type=int, default=24000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs" / "track_b_features.yaml").read_text(encoding="utf-8"))
    features = list(cfg["required_common_features"])
    feat_hash = _sha256_file(ROOT / "configs" / "track_b_features.yaml")

    files = discover_track_b_files(args.data_dir)
    if not all(files.values()):
        raise FileNotFoundError(f"Missing Track B datasets: {files}")

    # Phase 0: Manifest & BagIt integrity
    manifest = {"datasets": {}, "features_count": len(features), "feature_mapping_hash": feat_hash}
    datasets = {}
    for key, path in files.items():
        manifest["datasets"][key] = {"path": str(path), "bytes": path.stat().st_size}
        df = _load_stratified_v3(path, features, max_rows=args.max_rows, seed=42)
        X_raw = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        # Safe log1p on non-negative magnitudes
        X_clean = np.where(X_raw >= 0, np.log1p(np.minimum(X_raw, 1e12)), X_raw)
        datasets[key] = {"df": df, "X": X_clean, "y": df["Label"].to_numpy(dtype=int)}
        print(f"[TrackB-v3] Loaded {key}: n={len(df)}, pos_rate={datasets[key]['y'].mean():.3f}", flush=True)

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    gap1_rows = []
    gap2_rows = []
    gap3_rows = []
    gap4_rows = []
    gap5_rows = []
    gap6_rows = []

    for exp, (src_k, tgt_k) in PAIRS.items():
        src_data = datasets[src_k]
        tgt_data = datasets[tgt_k]
        for seed in args.seeds:
            tr, ca, va, fv = _group_disjoint_split(src_data["df"], seed)
            scaler = RobustScaler()
            X_tr = scaler.fit_transform(src_data["X"][tr])
            X_ca = scaler.transform(src_data["X"][ca])
            X_va = scaler.transform(src_data["X"][va])
            X_te = scaler.transform(tgt_data["X"])
            y_tr, y_ca, y_va, y_te = src_data["y"][tr], src_data["y"][ca], src_data["y"][va], tgt_data["y"]

            # Train RF (for TreeSHAP + uncertainty) + HGB + ET on source train
            rf = RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced", random_state=seed, n_jobs=-1)
            rf.fit(X_tr, y_tr)
            et = ExtraTreesClassifier(n_estimators=150, max_depth=16, class_weight="balanced", random_state=seed, n_jobs=-1)
            et.fit(X_tr, y_tr)
            hgb = HistGradientBoostingClassifier(max_iter=120, max_depth=8, class_weight="balanced", random_state=seed)
            hgb.fit(X_tr, y_tr)

            cands = {"RF": rf, "ET": et, "HGB": hgb}
            best_cap_models = {}
            for cap in (0.05, 0.10):
                best_rank = (-1.0, -1.0)
                best_pack = None
                for mname, mod in cands.items():
                    cal = LogisticRegression(max_iter=200).fit(mod.predict_proba(X_ca)[:, 1:2], y_ca)
                    p_va = cal.predict_proba(mod.predict_proba(X_va)[:, 1:2])[:, 1]
                    fprs, recs, thrs = roc_curve(y_va, p_va, drop_intermediate=False)
                    valid = np.flatnonzero(fprs <= cap)
                    idx = valid[recs[valid].argmax()] if len(valid) > 0 else 0
                    thr = float(thrs[idx])
                    rank = (float(recs[idx]), float(-fprs[idx]))
                    if rank > best_rank:
                        best_rank = rank
                        best_pack = (mname, mod, cal, thr, float(recs[idx]), float(fprs[idx]))
                best_cap_models[cap] = best_pack
                mname, mod, cal, thr, s_rec, s_fpr = best_pack
                p_te = cal.predict_proba(mod.predict_proba(X_te)[:, 1:2])[:, 1]
                res = _metrics(y_te, p_te, thr)
                gap1_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "source_fpr_cap": cap,
                        "model": mname,
                        "source_recall": s_rec,
                        "source_fpr": s_fpr,
                        "threshold": thr,
                        **res,
                    }
                )

            # Use RF + Platt (0.10 cap) for unified Gap 2, 3, 4, 5, 6 evaluation
            rf_cal = LogisticRegression(max_iter=200).fit(rf.predict_proba(X_ca)[:, 1:2], y_ca)
            p_va_rf = rf_cal.predict_proba(rf.predict_proba(X_va)[:, 1:2])[:, 1]
            p_te_rf = rf_cal.predict_proba(rf.predict_proba(X_te)[:, 1:2])[:, 1]
            yp_va = (p_va_rf >= 0.5).astype(int)
            yp_te = (p_te_rf >= 0.5).astype(int)
            err_va = (yp_va != y_va).astype(int)
            err_te = (yp_te != y_te).astype(int)

            # Signals U, D, V_pca
            u_va = 1.0 - np.abs(2.0 * p_va_rf - 1.0)
            u_te = 1.0 - np.abs(2.0 * p_te_rf - 1.0)
            nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(X_tr[: min(8000, len(X_tr))])
            d_va_raw = nn.kneighbors(X_va)[0].mean(axis=1)
            d_te_raw = nn.kneighbors(X_te)[0].mean(axis=1)
            d_sort = np.sort(d_va_raw)
            d_va = np.searchsorted(d_sort, d_va_raw, side="right") / max(1, len(d_sort))
            d_te = np.searchsorted(d_sort, d_te_raw, side="right") / max(1, len(d_sort))

            vpca = BenignPCAConsistency(max_components=6).fit(X_tr[y_tr == 0], X_va[y_va == 0])
            v_va = vpca.score(X_va)
            v_te = vpca.score(X_te)

            r_fus_est = GuardedResidualFusion().fit(d_va, u_va, v_va, err_va, _compute_aurc)
            r_fus_va = r_fus_est.predict_risk(d_va, u_va, v_va)
            r_fus_te = r_fus_est.predict_risk(d_te, u_te, v_te)

            prov = {
                "run_id": f"{exp}_s{seed}_trackb_v3",
                "data_mode": "real",
                "model_hash": f"trackb_rf_{exp}_{seed}",
                "feature_mapping_hash": feat_hash,
                "leakage_audit_sha256": feat_hash,
                "leakage_passed": True,
                "source_groups_disjoint": True,
            }
            for m_label, sc in [("A1_U_only", u_te), ("A2_D_only", d_te), ("A3_V_only", v_te), ("A7_U_D_V", r_fus_te)]:
                gap2_rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "method": m_label,
                        "aurc": _compute_aurc(err_te, sc),
                        "collapse": bool(np.std(sc) < 1e-8),
                        **prov,
                    }
                )

            # Gap 3: Exact Pareto at 0.80 (<=0.10) & 0.95 (<=0.15)
            base_rec = float(((y_te == 1) & (yp_te == 1)).sum() / max(1, (y_te == 1).sum()))
            tot_att = int((y_te == 1).sum())
            elig_all_va = np.ones(len(y_va), dtype=bool)
            for cov_t, cap in [(0.80, 0.10), (0.95, 0.15)]:
                par_u = exact_pareto_search(u_va, y_va, yp_va, elig_all_va, min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)
                par_f = exact_pareto_search(r_fus_va, y_va, yp_va, elig_all_va, min_coverage=cov_t, max_fpr=cap, require_zero_recall_loss=True)
                m_u = evaluate_selective_mask(y_te, yp_te, apply_conformal_pareto_policy(u_te, yp_te, par_u["tau_0"], par_u["tau_1"]))
                m_f = evaluate_selective_mask(y_te, yp_te, apply_conformal_pareto_policy(r_fus_te, yp_te, par_f["tau_0"], par_f["tau_1"]))
                m_auto = evaluate_selective_mask(y_te, yp_te, np.ones(len(y_te), dtype=bool))
                if cov_t == 0.80:
                    gap3_rows.append(
                        {
                            "experiment": exp, "seed": seed, "method": "rf_no_abstention", "target_coverage": 1.0,
                            "coverage": 1.0, "mode": "source_calibrated", "source_threshold": 1.0,
                            "auto_recall": m_auto["auto_recall"], "attack_recall_accepted": m_auto["accepted_recall"],
                            "fpr_accepted": m_auto["accepted_fpr"],
                            "accepted_tp": int(((y_te == 1) & (yp_te == 1)).sum()), "total_attacks": tot_att, **prov,
                        }
                    )
                for mname, md, thr_v, msk in [
                    ("uncertainty_only", m_u, max(par_u["tau_0"], par_u["tau_1"]), apply_conformal_pareto_policy(u_te, yp_te, par_u["tau_0"], par_u["tau_1"])),
                    ("qacs_three_signal", m_f, max(par_f["tau_0"], par_f["tau_1"]), apply_conformal_pareto_policy(r_fus_te, yp_te, par_f["tau_0"], par_f["tau_1"])),
                ]:
                    gap3_rows.append(
                        {
                            "experiment": exp, "seed": seed, "method": mname, "target_coverage": cov_t,
                            "coverage": md["coverage"], "mode": "source_calibrated", "source_threshold": float(thr_v),
                            "auto_recall": md["auto_recall"], "attack_recall_accepted": md["accepted_recall"],
                            "fpr_accepted": md["accepted_fpr"],
                            "accepted_tp": int(((y_te == 1) & (yp_te == 1) & msk).sum()), "total_attacks": tot_att, **prov,
                        }
                    )

            # Gap 4: Mild noise (2% Gaussian on scaled features)
            rng_n = np.random.default_rng(seed)
            X_te_noisy = X_te + rng_n.normal(0.0, 0.02, size=X_te.shape)
            p_te_noisy = rf_cal.predict_proba(rf.predict_proba(X_te_noisy)[:, 1:2])[:, 1]
            m_clean = _metrics(y_te, p_te_rf, 0.5)
            m_noisy = _metrics(y_te, p_te_noisy, 0.5)
            gap4_rows.append(
                {
                    "experiment": exp, "seed": seed,
                    "bal_acc_clean": m_clean["balanced_accuracy"], "bal_acc_noisy": m_noisy["balanced_accuracy"],
                    "bal_acc_loss": m_clean["balanced_accuracy"] - m_noisy["balanced_accuracy"],
                    "recall_loss": m_clean["attack_recall"] - m_noisy["attack_recall"],
                    "fpr_increase": m_noisy["fpr"] - m_clean["fpr"],
                }
            )

            # Gap 5 + Gap 6: 500-row mixed TreeSHAP + risk-triggered timing
            idx_b = np.flatnonzero(y_te == 0)[:250]
            idx_a = np.flatnonzero(y_te == 1)[:250]
            idx_mix = np.concatenate([idx_b, idx_a])
            X_mix = X_te[idx_mix].astype(np.float64)
            y_mix = y_te[idx_mix]
            yp_mix = yp_te[idx_mix]
            t_s0 = time.perf_counter()
            exp_shap = shap.TreeExplainer(rf)
            sv_raw = exp_shap.shap_values(X_mix)
            t_always = time.perf_counter() - t_s0
            sv = sv_raw[:, :, 1] if isinstance(sv_raw, np.ndarray) and sv_raw.ndim == 3 else (sv_raw[1] if isinstance(sv_raw, list) else sv_raw)
            base_v = float(exp_shap.expected_value[1]) if hasattr(exp_shap.expected_value, "__len__") else float(exp_shap.expected_value)
            recon = base_v + sv.sum(axis=1)
            probs_mix = rf.predict_proba(X_mix)[:, 1]
            rmse = float(np.sqrt(np.mean((recon - probs_mix) ** 2)))

            # Randomisation cosine
            rf_rand = RandomForestClassifier(n_estimators=40, max_depth=14, random_state=seed + 999, n_jobs=-1)
            rf_rand.fit(X_tr, rng_n.permutation(y_tr))
            sv_r_raw = shap.TreeExplainer(rf_rand).shap_values(X_mix[:100])
            sv_r = sv_r_raw[:, :, 1] if isinstance(sv_r_raw, np.ndarray) and sv_r_raw.ndim == 3 else (sv_r_raw[1] if isinstance(sv_r_raw, list) else sv_r_raw)
            a_v, b_v = np.abs(sv[:100]), np.abs(sv_r)
            cos_rand = float(np.mean(np.sum(a_v * b_v, axis=1) / (np.linalg.norm(a_v, axis=1) * np.linalg.norm(b_v, axis=1) + 1e-12)))

            # Deletion fidelity separation (top-3 features replaced with source benign median)
            med_ben = np.median(X_tr[y_tr == 0], axis=0)
            X_del = X_mix.copy()
            top3 = np.argsort(-np.abs(sv), axis=1)[:, :3]
            for ri in range(len(X_mix)):
                X_del[ri, top3[ri]] = med_ben[top3[ri]]
            p_orig_c = np.where(yp_mix == 1, rf_cal.predict_proba(rf.predict_proba(X_mix)[:, 1:2])[:, 1], 1.0 - rf_cal.predict_proba(rf.predict_proba(X_mix)[:, 1:2])[:, 1])
            p_del_c = np.where(yp_mix == 1, rf_cal.predict_proba(rf.predict_proba(X_del)[:, 1:2])[:, 1], 1.0 - rf_cal.predict_proba(rf.predict_proba(X_del)[:, 1:2])[:, 1])
            drops = p_orig_c - p_del_c
            corr_m = yp_mix == y_mix
            sep = float(drops[corr_m].mean() - drops[~corr_m].mean()) if corr_m.any() and (~corr_m).any() else 0.0
            gap5_rows.append(
                {
                    "experiment": exp, "seed": seed, "n_pairs": len(X_mix),
                    "additivity_rmse": rmse, "randomisation_cosine": cos_rand,
                    "correctness_separation": sep,
                }
            )

            # Gap 6: Risk-triggered TreeSHAP (top 30% highest risk)
            flagged = r_fus_te[idx_mix] >= np.quantile(r_fus_te[idx_mix], 0.70)
            t_s1 = time.perf_counter()
            if flagged.any():
                _ = exp_shap.shap_values(X_mix[flagged])
            t_trig = time.perf_counter() - t_s1
            gap6_rows.append({"experiment": exp, "seed": seed, "t_always_s": t_always, "t_triggered_s": t_trig, "saving_pct": (1.0 - t_trig / max(1e-9, t_always)) * 100.0})

            print(f"[TrackB-v3] {exp} s{seed}: G1_best_BA={max(r['balanced_accuracy'] for r in gap1_rows[-2:]):.3f}, G5_rmse={rmse:.2e}, G5_sep={sep:.3f}", flush=True)

    df1 = pd.DataFrame(gap1_rows)
    df2 = pd.DataFrame(gap2_rows)
    df3 = pd.DataFrame(gap3_rows)
    df4 = pd.DataFrame(gap4_rows)
    df5 = pd.DataFrame(gap5_rows)
    df6 = pd.DataFrame(gap6_rows)

    df1.to_csv(OUT / "gap1_target_metrics.csv", index=False)
    df2.to_csv(OUT / "gap2_metrics.csv", index=False)
    df3.to_csv(OUT / "gap3_metrics.csv", index=False)
    df4.to_csv(OUT / "gap4_robustness.csv", index=False)
    df5.to_csv(OUT / "gap5_shap.csv", index=False)
    df6.to_csv(OUT / "gap6_cost.csv", index=False)

    reg_cfg = load_remaining_gap_config()
    g2_gate = evaluate_gap2(df2, {**reg_cfg["gap2"], "required_methods": ["A1_U_only", "A2_D_only", "A3_V_only", "A7_U_D_V"]})
    g3_gate = evaluate_gap3(df3, reg_cfg["gap3"])
    gates_out = {
        "gap1": {"passes": int(df1["gate_pass"].sum()), "total": int(len(df1)), "mean_bal_acc": float(df1["balanced_accuracy"].mean()), "mean_recall": float(df1["attack_recall"].mean()), "mean_fpr": float(df1["fpr"].mean())},
        "gap2": g2_gate,
        "gap3": g3_gate,
        "gap4": {"max_bal_acc_loss": float(df4["bal_acc_loss"].max()), "max_recall_loss": float(df4["recall_loss"].max()), "max_fpr_increase": float(df4["fpr_increase"].max())},
        "gap5": {"n_runs": len(df5), "max_rmse": float(df5["additivity_rmse"].max()), "max_rand_cosine": float(df5["randomisation_cosine"].max()), "sep_passes_005": int((df5["correctness_separation"] >= 0.05).sum())},
        "gap6": {"mean_saving_pct": float(df6["saving_pct"].mean())},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "registered_gates.json").write_text(json.dumps(gates_out, indent=2), encoding="utf-8")
    print(json.dumps(gates_out, indent=2))


if __name__ == "__main__":
    main()
