"""Part B: Gap 5 Calibrated Deletion Fidelity & Class-Conditional Separation across 18 runs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_replay import iter_all_18_bundles, valid_rows
from src.explainability.cohort_builder import sample_mixed_cohort
from src.explainability.conditional_separation import class_conditional_separation, separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics
from src.explainability.reliability import topk

OUT = ROOT / "results" / "hybrid_gaps" / "gap5_calibrated"
FEATURE_COLS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    cls_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        system = bundle["system"]
        rf = system.clf

        valid_idx = np.flatnonzero(valid_rows(system, test.raw[FEATURE_COLS]))
        idx_rel, _ = sample_mixed_cohort(test.y[valid_idx], n_total=500, seed=seed)
        c1_ids = valid_idx[idx_rel]

        raw_c1 = test.raw.iloc[c1_ids][FEATURE_COLS].reset_index(drop=True)
        y_c1 = test.y[c1_ids]
        X_c1 = np.asarray(system.pre.transform(raw_c1), dtype=np.float64)
        bg_mean = np.asarray(bundle["s_train"].X, dtype=np.float64).mean(axis=0)

        expl = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
        sv = expl.shap_values(X_c1, check_additivity=False)
        phi = np.asarray(sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv), dtype=np.float64)

        p_raw = rf.predict_proba(X_c1)[:, 1]
        p_cal = system.cal.predict(p_raw) if system.cal is not None else p_raw
        y_pred = (p_cal >= system.cfg.threshold).astype(int)
        correct = y_pred == y_c1

        cols_topk = topk(phi, 3)
        X_mask = X_c1.copy()
        X_mask[np.arange(len(X_c1))[:, None], cols_topk] = bg_mean[cols_topk]
        p_mask_raw = rf.predict_proba(X_mask)[:, 1]
        p_mask_cal = system.cal.predict(p_mask_raw) if system.cal is not None else p_mask_raw

        del_cal = compute_deletion_metrics(p_cal, p_mask_cal, y_pred)
        sep_orig = separation_estimate(del_cal["fidelity_orig"], correct, min_support=20)
        sep_norm = separation_estimate(del_cal["fidelity_norm"], correct, min_support=20)
        sep_sign = separation_estimate(del_cal["fidelity_signed"], correct, min_support=20)

        for r in class_conditional_separation(del_cal["fidelity_norm"], correct, y_pred, min_support=20):
            cls_rows.append({"experiment": exp, "seed": seed, **r})

        rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "cal_orig_sep": sep_orig["separation"],
                "cal_orig_status": sep_orig["status"],
                "cal_norm_sep": sep_norm["separation"],
                "cal_norm_status": sep_norm["status"],
                "cal_signed_sep": sep_sign["separation"],
                "cal_signed_status": sep_sign["status"],
            }
        )
        print(f"[gap5-cal] {exp} s{seed}: orig={sep_orig['separation']:.4f}, norm={sep_norm['separation']:.4f}, signed={sep_sign['separation']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "calibrated_separation.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(OUT / "class_conditional_separation.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s | cal_orig>=0.05={(df['cal_orig_sep']>=0.05).sum()}/18 | cal_norm>=0.05={(df['cal_norm_sep']>=0.05).sum()}/18 | cal_signed>=0.05={(df['cal_signed_sep']>=0.05).sum()}/18")


if __name__ == "__main__":
    main()
