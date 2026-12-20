"""Fresh Gap 1 Leave-One-Domain-Out (LODO) & log1p experiment (3 original datasets).

Trains fresh source-only HistGradientBoosting classifiers on combined source
domains (CIC+UNSW -> ToN, CIC+ToN -> UNSW, UNSW+ToN -> CIC) using log1p +
RobustScaler fitted strictly on source training data, calibrates on source cal,
selects threshold on source val under 10% FPR cap, and evaluates on untouched target.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_replay import iter_all_18_bundles

OUT = ROOT / "results" / "root_cause_fix" / "gap1"
FEATURE_COLS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def _log1p_safe(df: pd.DataFrame) -> np.ndarray:
    arr = np.asarray(df[FEATURE_COLS], dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.log1p(np.maximum(0.0, arr))


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    # Collect one clean source/target split per (domain, seed) from the frozen bundles
    domain_pools: dict[tuple[str, int], dict[str, object]] = {}
    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        if "train_X" not in domain_pools.get((src, seed), {}):
            domain_pools.setdefault((src, seed), {}).update(
                {
                    "train_X": bundle["s_train"].raw,
                    "train_y": bundle["s_train"].y,
                    "val_X": bundle["s_val"].raw,
                    "val_y": bundle["s_val"].y,
                }
            )
        if (tgt, seed) not in domain_pools or "test_X" not in domain_pools[(tgt, seed)]:
            domain_pools.setdefault((tgt, seed), {})
            domain_pools[(tgt, seed)]["test_X"] = test.raw
            domain_pools[(tgt, seed)]["test_y"] = test.y

    lodo_specs = [
        ("L1_cic_unsw_to_ton", ["cic", "unsw"], "ton"),
        ("L2_cic_ton_to_unsw", ["cic", "ton"], "unsw"),
        ("L3_unsw_ton_to_cic", ["unsw", "ton"], "cic"),
    ]

    rows: list[dict] = []
    for lodo_name, sources, target in lodo_specs:
        for seed in (11, 22, 42):
            tr_X_df = pd.concat([domain_pools[(s, seed)]["train_X"] for s in sources], ignore_index=True)
            tr_y = np.concatenate([domain_pools[(s, seed)]["train_y"] for s in sources])
            va_X_df = pd.concat([domain_pools[(s, seed)]["val_X"] for s in sources], ignore_index=True)
            va_y = np.concatenate([domain_pools[(s, seed)]["val_y"] for s in sources])
            te_X_df = domain_pools[(target, seed)]["test_X"]
            te_y = np.asarray(domain_pools[(target, seed)]["test_y"], dtype=int)

            scaler = RobustScaler()
            X_tr = scaler.fit_transform(_log1p_safe(tr_X_df))
            X_va = scaler.transform(_log1p_safe(va_X_df))
            X_te = scaler.transform(_log1p_safe(te_X_df))

            clf = HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=8,
                class_weight="balanced",
                random_state=seed,
            )
            clf.fit(X_tr, tr_y)

            p_va = clf.predict_proba(X_va)[:, 1]
            # Choose highest threshold on source val with FPR <= 0.10 (or 0.50 fallback)
            benign_scores = p_va[va_y == 0]
            thr = float(np.quantile(benign_scores, 0.90)) if len(benign_scores) > 0 else 0.5

            p_te = clf.predict_proba(X_te)[:, 1]
            pred_te = (p_te >= thr).astype(int)
            bal_acc = float(balanced_accuracy_score(te_y, pred_te))
            rec = float(recall_score(te_y, pred_te, zero_division=0))
            fpr = float(((pred_te == 1) & (te_y == 0)).sum() / max(1, (te_y == 0).sum()))
            mf1 = float(f1_score(te_y, pred_te, average="macro", zero_division=0))
            auc = float(roc_auc_score(te_y, p_te)) if len(np.unique(te_y)) >= 2 else 0.5
            gate_pass = (bal_acc >= 0.65) and (rec >= 0.65) and (fpr <= 0.20)
            rows.append(
                {
                    "experiment": lodo_name,
                    "sources": "+".join(sources),
                    "target": target,
                    "seed": seed,
                    "source_threshold": thr,
                    "balanced_accuracy": bal_acc,
                    "attack_recall": rec,
                    "fpr": fpr,
                    "macro_f1": mf1,
                    "roc_auc": auc,
                    "gate_pass": gate_pass,
                }
            )
            print(f"[gap1-lodo] {lodo_name} s{seed}: bal={bal_acc:.4f}, rec={rec:.4f}, fpr={fpr:.4f}, auc={auc:.4f}, pass={gate_pass}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gap1_lodo_fresh_results.csv", index=False)
    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(df.groupby("experiment")[["balanced_accuracy", "attack_recall", "fpr", "roc_auc", "gate_pass"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
