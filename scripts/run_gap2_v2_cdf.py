"""Part A: Gap 2 F_COMMON_V2 (14 features) V_pca + Source-CDF D Fusion across 18 runs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.fix_gap1_advanced import _load_v3c
from src.defense.pca_consistency import BenignPCAConsistency
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison

OUT = ROOT / "results" / "hybrid_gaps" / "gap2_v2"


def compute_aurc(errors: np.ndarray, risk: np.ndarray) -> float:
    order = np.argsort(risk, kind="mergesort")
    cum = np.cumsum(errors[order]) / np.arange(1, len(errors) + 1)
    return float(np.mean(cum))


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    # _load_v3c returns (X_cont [14 F_COMMON_V2], X_cat [4 proto], y)
    data = {ds: _load_v3c(ds, max_rows=25000) for ds in ("cic", "unsw", "ton")}
    pairs = [
        ("E1", "cic", "unsw"),
        ("E2", "cic", "ton"),
        ("E3", "unsw", "cic"),
        ("E4", "unsw", "ton"),
        ("E5", "ton", "cic"),
        ("E6", "ton", "unsw"),
    ]
    rows = []

    for exp, src, tgt in pairs:
        Xc_s, _, y_s = data[src]
        Xc_t, _, y_t = data[tgt]
        for seed in (11, 22, 42):
            idx = np.arange(len(y_s))
            i_tr, i_tmp = train_test_split(idx, test_size=0.40, stratify=y_s, random_state=seed)
            i_cal, i_val = train_test_split(i_tmp, test_size=0.50, stratify=y_s[i_tmp], random_state=seed)

            scaler = RobustScaler()
            X_tr = scaler.fit_transform(Xc_s[i_tr])
            X_cal = scaler.transform(Xc_s[i_cal])
            X_val = scaler.transform(Xc_s[i_val])
            X_te = scaler.transform(Xc_t)

            clf = HistGradientBoostingClassifier(max_iter=120, max_depth=8, early_stopping=True, class_weight="balanced", random_state=seed)
            clf.fit(X_tr, y_s[i_tr])

            p_cal = clf.predict_proba(X_cal)[:, 1].reshape(-1, 1)
            platt = LogisticRegression(C=1.0, max_iter=200).fit(p_cal, y_s[i_cal])
            p_val = platt.predict_proba(clf.predict_proba(X_val)[:, 1].reshape(-1, 1))[:, 1]
            p_te = platt.predict_proba(clf.predict_proba(X_te)[:, 1].reshape(-1, 1))[:, 1]

            ben_val = p_val[y_s[i_val] == 0]
            thr = float(np.quantile(ben_val, 0.90)) if len(ben_val) > 0 else 0.5
            err_val = ((p_val >= thr).astype(int) != y_s[i_val]).astype(int)
            err_te = ((p_te >= thr).astype(int) != y_t).astype(int)

            # Domain distance D_14 via 5-NN on source train + empirical CDF on s_cal
            nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(X_tr[: min(8000, len(X_tr))])
            d_cal_raw = nn.kneighbors(X_cal)[0].mean(axis=1)
            d_cal_sorted = np.sort(d_cal_raw)
            d_val = np.searchsorted(d_cal_sorted, nn.kneighbors(X_val)[0].mean(axis=1), side="right") / float(len(d_cal_sorted))
            d_te = np.searchsorted(d_cal_sorted, nn.kneighbors(X_te)[0].mean(axis=1), side="right") / float(len(d_cal_sorted))

            X_tr_ben = X_tr[y_s[i_tr] == 0]
            X_cal_ben = X_cal[y_s[i_cal] == 0]
            cal_ben = X_cal_ben if len(X_cal_ben) > 10 else X_tr_ben

            # Select best (rank, w_d) strictly on s_val AURC
            best_aurc = float("inf")
            best_r, best_w = 2, 0.5
            pca_models = {r: BenignPCAConsistency(max_components=r).fit(X_tr_ben, cal_ben) for r in (1, 2, 3, 4)}
            for r, pm in pca_models.items():
                v_val = pm.score(X_val)
                for w in np.linspace(0.1, 0.9, 9):
                    a = compute_aurc(err_val, w * d_val + (1.0 - w) * v_val)
                    if a < best_aurc:
                        best_aurc, best_r, best_w = a, r, float(w)

            v_val_best = pca_models[best_r].score(X_val)
            v_te_best = pca_models[best_r].score(X_te)

            if len(np.unique(err_val)) >= 2:
                lr = LogisticRegression(C=0.5, max_iter=200, random_state=seed).fit(np.column_stack([d_val, v_val_best]), err_val)
                r_log_te = lr.predict_proba(np.column_stack([d_te, v_te_best]))[:, 1]
            else:
                r_log_te = d_te

            cands = {
                "R0_D_only_14": d_te,
                "R_Vpca_14_only": v_te_best,
                "R_Equal_14": 0.5 * d_te + 0.5 * v_te_best,
                "R_CDF_14_opt": best_w * d_te + (1.0 - best_w) * v_te_best,
                "R_Log_14": r_log_te,
            }
            aurc_d = compute_aurc(err_te, d_te)
            for cid, sc in cands.items():
                aurc = compute_aurc(err_te, sc)
                auroc = float(roc_auc_score(err_te, sc)) if len(np.unique(err_te)) >= 2 and np.std(sc) > 0 else 0.5
                rows.append(
                    {
                        "experiment": exp,
                        "seed": seed,
                        "config": cid,
                        "selected_rank": best_r,
                        "selected_wd": best_w,
                        "aurc": aurc,
                        "d_only_aurc": aurc_d,
                        "rel_gain_vs_d_pct": ((aurc_d - aurc) / aurc_d * 100.0) if aurc_d > 0 else 0.0,
                        "error_auroc": auroc,
                        "collapsed": int(np.std(sc) < 1e-8),
                    }
                )
        print(f"[gap2-v2] {exp}: done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "ablation.csv", index=False)

    r0 = df[df["config"] == "R0_D_only_14"][["experiment", "seed", "aurc"]].rename(columns={"aurc": "d_aurc"})
    stat_rows = []
    for cid in ["R_Vpca_14_only", "R_Equal_14", "R_CDF_14_opt", "R_Log_14"]:
        sub = df[df["config"] == cid].merge(r0, on=["experiment", "seed"])
        stat_rows.append(paired_comparison(sub["d_aurc"], sub["aurc"], f"D14_minus_{cid}"))
    stat_df = apply_holm_to_results(stat_rows)
    stat_df.to_csv(OUT / "paired_statistics.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")

    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(df.groupby("config")[["aurc", "rel_gain_vs_d_pct", "error_auroc", "collapsed"]].mean().round(4).to_string())
    print("\n=== Paired Statistics vs D14_only ===")
    print(stat_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
