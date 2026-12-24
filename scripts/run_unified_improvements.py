"""Run V_soft (Gap 2) and class-conditional selective prediction (Gap 3) across E1-E6."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.selective_policies import class_conditional_accept, evaluate_selective_mask
from src.defense.soft_consistency import SoftConsistencyEstimator
from src.evaluation.remaining_replay import iter_all_18_bundles


def compute_aurc(risk: np.ndarray, errors: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    sorted_err = np.asarray(errors, dtype=np.float64)[order]
    n = len(sorted_err)
    if n == 0:
        return 0.0
    cum_risk = np.cumsum(sorted_err) / np.arange(1, n + 1, dtype=np.float64)
    return float(np.mean(cum_risk))

UNIFIED = ROOT / "results" / "unified"


def main() -> None:
    (UNIFIED / "gap2").mkdir(parents=True, exist_ok=True)
    (UNIFIED / "gap3").mkdir(parents=True, exist_ok=True)

    gap2_rows = []
    gap3_rows = []

    for exp, source, target, seed, bundle, test in iter_all_18_bundles():
        system = bundle["system"]
        s_train = bundle["s_train"]
        s_sel = bundle["s_val"]

        # Fit V_soft strictly on source training features
        X_train = np.asarray(s_train.X, dtype=np.float64)
        v_soft_est = SoftConsistencyEstimator().fit(X_train)

        X_sel = np.asarray(system.pre.transform(s_sel.raw), dtype=np.float64)
        X_tgt = np.asarray(system.pre.transform(test.raw), dtype=np.float64)

        v_soft_tgt = v_soft_est.score(X_tgt)
        collapsed = bool(np.std(v_soft_tgt) < 1e-8)

        dec_sel = system.decide(s_sel.raw)
        dec_tgt = system.decide(test.raw)

        # Combine U + D + V_soft (normalized on source selection split)
        v_soft_sel = v_soft_est.score(X_sel)
        v_scale = float(np.quantile(v_soft_sel, 0.99)) + 1e-8
        v_norm_tgt = np.clip(v_soft_tgt / v_scale, 0.0, 1.0)
        r_vsoft = 0.4 * dec_tgt["U"] + 0.4 * dec_tgt["D"] + 0.2 * v_norm_tgt

        err_orig = (dec_tgt["label"] != test.y).astype(int)
        aurc_orig = float(compute_aurc(dec_tgt["R"], err_orig))
        aurc_vsoft = float(compute_aurc(r_vsoft, err_orig))
        aurc_vonly = float(compute_aurc(v_norm_tgt, err_orig))

        gap2_rows.append(
            {
                "experiment": exp,
                "source": source,
                "target": target,
                "seed": seed,
                "v_soft_std": float(np.std(v_soft_tgt)),
                "v_soft_collapsed": collapsed,
                "aurc_orig": aurc_orig,
                "aurc_vsoft_fusion": aurc_vsoft,
                "aurc_vonly": aurc_vonly,
                "pct_gain_over_orig": ((aurc_orig - aurc_vsoft) / max(aurc_orig, 1e-8)) * 100.0,
            }
        )

        # Gap 3: Source-only class-conditional thresholds targeting 80% coverage per predicted class
        r_sel = dec_sel["R"]
        yp_sel = dec_sel["label"]
        tau_n = float(np.quantile(r_sel[yp_sel == 0], 0.80)) if (yp_sel == 0).any() else float(np.quantile(r_sel, 0.80))
        tau_a = float(np.quantile(r_sel[yp_sel == 1], 0.95)) if (yp_sel == 1).any() else float(np.quantile(r_sel, 0.95))

        acc_mask = class_conditional_accept(dec_tgt["R"], dec_tgt["label"], tau_n, tau_a)
        m_cc = evaluate_selective_mask(test.y, dec_tgt["label"], acc_mask)
        gap3_rows.append(
            {
                "experiment": exp,
                "source": source,
                "target": target,
                "seed": seed,
                "tau_normal": tau_n,
                "tau_attack": tau_a,
                **m_cc,
            }
        )

    g2_df = pd.DataFrame(gap2_rows)
    g3_df = pd.DataFrame(gap3_rows)
    g2_df.to_csv(UNIFIED / "gap2" / "v_soft_fusion_results.csv", index=False)
    g3_df.to_csv(UNIFIED / "gap3" / "class_conditional_selective_results.csv", index=False)
    print("=== Gap 2 V_soft Summary ===")
    print(f"Collapsed runs: {int(g2_df['v_soft_collapsed'].sum())} / {len(g2_df)}")
    print(g2_df.groupby("experiment")[["aurc_orig", "aurc_vsoft_fusion", "pct_gain_over_orig"]].mean().to_string())
    print("\n=== Gap 3 Class-Conditional Selective Summary ===")
    print(g3_df.groupby("experiment")[["coverage", "auto_recall", "accepted_recall", "accepted_fpr"]].mean().to_string())


if __name__ == "__main__":
    main()
