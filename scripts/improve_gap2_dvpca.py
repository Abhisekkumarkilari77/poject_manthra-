"""Gap 2 Improvement: Rank-1/2 V_pca + Source-Weighted D + V_pca Fusion (no noisy U)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.pca_consistency import BenignPCAConsistency
from src.defense.soft_consistency import SoftConsistencyEstimator
from src.evaluation.remaining_replay import iter_all_18_bundles
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "hybrid_gaps" / "gap2"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        system = bundle["system"]
        s_train = bundle["s_train"]
        s_val = bundle["s_val"]
        X_tr = np.asarray(s_train.X, dtype=np.float64)
        y_tr = np.asarray(s_train.y, dtype=int)
        X_tr_ben = X_tr[y_tr == 0]
        X_va = np.asarray(system.pre.transform(s_val.raw), dtype=np.float64)
        y_va = np.asarray(s_val.y, dtype=int)
        X_va_ben = X_va[y_va == 0]
        cal_ben = X_va_ben if len(X_va_ben) > 10 else X_tr_ben

        vpca_r1 = BenignPCAConsistency(max_components=1).fit(X_tr_ben, cal_ben)
        vpca_r2 = BenignPCAConsistency(max_components=2).fit(X_tr_ben, cal_ben)
        vsoft = SoftConsistencyEstimator().fit(X_tr)

        d_src = system.decide(s_val.raw)
        dom_src = np.asarray(d_src["D"], dtype=np.float64)
        err_src = (np.asarray(d_src["label"], dtype=int) != y_va).astype(int)
        v1_src, v2_src, vs_src = vpca_r1.score(X_va), vpca_r2.score(X_va), vsoft.score(X_va)

        # Select optimal weight w_d in [0.1..0.9] on source validation AURC
        best_w_r1, best_aurc_r1 = 0.5, float("inf")
        best_w_r2, best_aurc_r2 = 0.5, float("inf")
        for w in np.linspace(0.1, 0.9, 9):
            a1 = compute_aurc(err_src, w * dom_src + (1.0 - w) * v1_src)
            if a1 < best_aurc_r1:
                best_aurc_r1, best_w_r1 = a1, float(w)
            a2 = compute_aurc(err_src, w * dom_src + (1.0 - w) * v2_src)
            if a2 < best_aurc_r2:
                best_aurc_r2, best_w_r2 = a2, float(w)

        d_tgt = system.decide(test.raw)
        X_te = np.asarray(system.pre.transform(test.raw), dtype=np.float64)
        dom_te = np.asarray(d_tgt["D"], dtype=np.float64)
        err_te = (np.asarray(d_tgt["label"], dtype=int) != np.asarray(test.y, dtype=int)).astype(int)
        v1_te, v2_te, vs_te = vpca_r1.score(X_te), vpca_r2.score(X_te), vsoft.score(X_te)

        cands = {
            "R0_D_only": dom_te,
            "I1_D_plus_Vpca_R1_opt": best_w_r1 * dom_te + (1.0 - best_w_r1) * v1_te,
            "I2_D_plus_Vpca_R2_opt": best_w_r2 * dom_te + (1.0 - best_w_r2) * v2_te,
            "I3_Equal_D_Vpca_R1": 0.5 * dom_te + 0.5 * v1_te,
            "I4_Equal_D_Vpca_R2": 0.5 * dom_te + 0.5 * v2_te,
            "I5_Tri_D_VpcaR2_Vsoft": 0.5 * dom_te + 0.25 * v2_te + 0.25 * vs_te,
        }
        aurc_d = compute_aurc(err_te, dom_te)
        for cid, sc in cands.items():
            aurc = compute_aurc(err_te, sc)
            auroc = float(roc_auc_score(err_te, sc)) if len(np.unique(err_te)) >= 2 and np.std(sc) > 0 else 0.5
            rows.append(
                {
                    "experiment": exp,
                    "seed": seed,
                    "config": cid,
                    "aurc": aurc,
                    "d_only_aurc": aurc_d,
                    "rel_gain_vs_d_pct": ((aurc_d - aurc) / aurc_d * 100.0) if aurc_d > 0 else 0.0,
                    "error_auroc": auroc,
                    "collapsed": int(np.std(sc) < 1e-8),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gap2_improved_ablation.csv", index=False)

    r0 = df[df["config"] == "R0_D_only"][["experiment", "seed", "aurc"]].rename(columns={"aurc": "d_aurc"})
    stat_rows = []
    for cid in ["I1_D_plus_Vpca_R1_opt", "I2_D_plus_Vpca_R2_opt", "I3_Equal_D_Vpca_R1", "I4_Equal_D_Vpca_R2", "I5_Tri_D_VpcaR2_Vsoft"]:
        sub = df[df["config"] == cid].merge(r0, on=["experiment", "seed"])
        stat_rows.append(paired_comparison(sub["d_aurc"], sub["aurc"], f"D_only_minus_{cid}"))
    stat_df = apply_holm_to_results(stat_rows)
    stat_df.to_csv(OUT / "gap2_improved_stats.csv", index=False)

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(df.groupby("config")[["aurc", "rel_gain_vs_d_pct", "error_auroc", "collapsed"]].mean().round(4).to_string())
    print("\n=== Paired Statistics vs D_only ===")
    print(stat_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
