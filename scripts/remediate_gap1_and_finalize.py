"""Phase 5: Gap 1 Three-Tier Evaluation (CSV_HARMONIZED_SCOPE + Track B v3) & FINAL_GAP_COMPLETION_MATRIX_V2."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_track_b_v3_pipeline import PAIRS, _group_disjoint_split, _load_stratified_v3, _metrics
from src.data.track_b_loader import discover_track_b_files
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "tables" / "remediated_gaps_v2"


def build_matrix_v2() -> pd.DataFrame:
    """Compare the archived v9 statuses with statuses read from the current gate files."""
    base_dir = ROOT / "results" / "final_gap_resolution_v9"

    def read(name):
        return json.loads((OUT / name).read_text(encoding="utf-8"))

    g1, g2, g3, g5 = (read(f"gap{i}_v2_gate.json") for i in (1, 2, 3, 5))
    tiers = g1["csv_harmonized_scope_tiers"]
    old = pd.read_csv(OUT / "prior/before_status_fix_20261224/v9/FINAL_GAP_COMPLETION_MATRIX.csv").set_index("gap")
    now = pd.read_csv(base_dir / "FINAL_GAP_COMPLETION_MATRIX.csv").set_index("gap")
    evidence = {
        1: f"0/36 registered CSV checks. Track B BA: zero-shot {tiers['Tier1_ZeroShot']['balanced_accuracy']:.3f}, target-recalibrated {tiers['Tier2_RecalibrationOnly']['balanced_accuracy']:.3f}, target-refit {tiers['Tier3_FullTargetRefit']['balanced_accuracy']:.3f}. Uniform PCAP blocked.",
        2: f"Mean gain {g2['improvement_fraction']:.2%}, 95% lower bound {g2['paired_improvement_ci95_lower']:.2%}; V constant in {g2['target_collapse_runs']['V']}/18 targets.",
        3: f"Coverage and FPR limits met in {g3['limits_met_count']}/36, of which {g3['limits_met_by_accepting_nearly_all']} accept nearly all flows; {g3['oracle_infeasible_count']} oracle-infeasible.",
        5: f"Correctness separation >=0.05 in {g5['best_cell_sep_passes']}/18 runs for the best SHAP variant.",
    }
    rows = [
        dict(gap=gap, old_status=old.loc[gap, "status"], new_status=now.loc[gap, "status"],
             delta_evidence=evidence.get(gap, now.loc[gap, "evidence"]))
        for gap in now.index
    ]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "FINAL_GAP_COMPLETION_MATRIX_V2.csv", index=False)
    return frame


def main() -> None:
    if "--matrix-only" in sys.argv[1:]:
        print(build_matrix_v2().to_string(index=False))
        return
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    # Verify baseline snapshot immutability first
    snap = json.loads((OUT / "baseline_snapshot.json").read_text(encoding="utf-8"))
    base_dir = ROOT / "results" / "final_gap_resolution_v9"
    for name, expected_hash in snap.items():
        actual_hash = hashlib.sha256((base_dir / name).read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise AssertionError(f"Baseline artifact mutated: {name}")

    # Gap 1 Three-Tier Evaluation on intact Track B NetFlow v3 (CSV_HARMONIZED_SCOPE)
    # Uniform PCAP track remains BLOCKED_EXTERNAL_DATA (UNSW-NB15.zip truncated, ToN-IoT PCAP missing)
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "track_b_features.yaml").read_text(encoding="utf-8"))
    features = list(cfg["required_common_features"])
    files = discover_track_b_files(ROOT / "Data_sets")

    datasets = {}
    for key, path in files.items():
        df = _load_stratified_v3(path, features, max_rows=18000, seed=42)
        X_raw = df[features].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        X_clean = np.where(X_raw >= 0, np.log1p(np.minimum(X_raw, 1e12)), X_raw)
        datasets[key] = {"df": df, "X": X_clean, "y": df["Label"].to_numpy(dtype=int)}

    tier_rows = []
    for exp, (src_k, tgt_k) in PAIRS.items():
        sd, td = datasets[src_k], datasets[tgt_k]
        for seed in (11, 22, 42):
            tr, ca, va, fv = _group_disjoint_split(sd["df"], seed)
            tr_t, ca_t, va_t, fv_t = _group_disjoint_split(td["df"], seed)

            scaler = RobustScaler()
            X_tr = scaler.fit_transform(sd["X"][tr])
            X_ca = scaler.transform(sd["X"][ca])
            X_va = scaler.transform(sd["X"][va])
            X_t_ca = scaler.transform(td["X"][ca_t])
            X_t_eval = scaler.transform(td["X"][fv_t])
            y_tr, y_ca, y_va = sd["y"][tr], sd["y"][ca], sd["y"][va]
            y_t_ca, y_t_eval = td["y"][ca_t], td["y"][fv_t]

            clf = HistGradientBoostingClassifier(max_iter=100, max_depth=8, class_weight="balanced", random_state=seed).fit(X_tr, y_tr)
            cal_src = LogisticRegression(max_iter=200).fit(clf.predict_proba(X_ca)[:, 1:2], y_ca)
            p_va = cal_src.predict_proba(clf.predict_proba(X_va)[:, 1:2])[:, 1]
            fprs, recs, thrs = roc_curve(y_va, p_va, drop_intermediate=False)
            valid = np.flatnonzero(fprs <= 0.10)
            thr_src = float(thrs[valid[recs[valid].argmax()]]) if len(valid) > 0 else 0.5

            # Tier 1: Zero-shot
            p_t1 = cal_src.predict_proba(clf.predict_proba(X_t_eval)[:, 1:2])[:, 1]
            m1 = _metrics(y_t_eval, p_t1, thr_src)
            tier_rows.append({"experiment": exp, "seed": seed, "tier": "Tier1_ZeroShot", "scope": "CSV_HARMONIZED_SCOPE", **m1})

            # Tier 2: Recalibration-only (frozen base weights, target cal subset for base-rate shift)
            cal_tgt = LogisticRegression(max_iter=200).fit(clf.predict_proba(X_t_ca)[:, 1:2], y_t_ca)
            p_t2_ca = cal_tgt.predict_proba(clf.predict_proba(X_t_ca)[:, 1:2])[:, 1]
            f2, r2, t2 = roc_curve(y_t_ca, p_t2_ca, drop_intermediate=False)
            v2 = np.flatnonzero(f2 <= 0.10)
            thr_t2 = float(t2[v2[r2[v2].argmax()]]) if len(v2) > 0 else 0.5
            p_t2 = cal_tgt.predict_proba(clf.predict_proba(X_t_eval)[:, 1:2])[:, 1]
            m2 = _metrics(y_t_eval, p_t2, thr_t2)
            tier_rows.append({"experiment": exp, "seed": seed, "tier": "Tier2_RecalibrationOnly", "scope": "CSV_HARMONIZED_SCOPE", **m2})

            # Tier 3: Full target refit (upper bound)
            clf_t = HistGradientBoostingClassifier(max_iter=100, max_depth=8, class_weight="balanced", random_state=seed).fit(scaler.transform(td["X"][tr_t]), td["y"][tr_t])
            cal_t3 = LogisticRegression(max_iter=200).fit(clf_t.predict_proba(X_t_ca)[:, 1:2], y_t_ca)
            p_t3 = cal_t3.predict_proba(clf_t.predict_proba(X_t_eval)[:, 1:2])[:, 1]
            m3 = _metrics(y_t_eval, p_t3, 0.5)
            tier_rows.append({"experiment": exp, "seed": seed, "tier": "Tier3_FullTargetRefit", "scope": "CSV_HARMONIZED_SCOPE", **m3})

    df_t = pd.DataFrame(tier_rows)
    df_t.to_csv(OUT / "gap1_v2_three_tier.csv", index=False)

    tier_summary = df_t.groupby("tier")[["balanced_accuracy", "attack_recall", "fpr", "gate_pass"]].mean().round(4).to_dict(orient="index")
    g1_gate = {
        "gap": 1,
        "uniform_pcap_status": "BLOCKED_EXTERNAL_DATA",
        "csv_harmonized_scope_tiers": tier_summary,
        "historical_p_holm": 0.03125,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (OUT / "gap1_v2_gate.json").write_text(json.dumps(g1_gate, indent=2), encoding="utf-8")

    build_matrix_v2()
    print("[Phase5] Complete:", json.dumps(g1_gate, indent=2))


if __name__ == "__main__":
    main()
