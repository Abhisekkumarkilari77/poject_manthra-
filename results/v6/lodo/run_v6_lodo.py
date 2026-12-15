"""QACS-IDS V6 Task 6 — Retrospective Three-Benchmark Leave-One-Dataset-Out (LODO) Evaluation.

Evaluates:
- LODO_CIC:  train on UNSW + ToN -> test on CIC
- LODO_UNSW: train on CIC + ToN  -> test on UNSW
- LODO_TON:  train on CIC + UNSW -> test on ToN
across seeds (11, 22, 42), with domain-balanced 50/50 source sampling and source-only calibration.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))

from common_v3_loader import FEATURES_6, iter_all_18_bundles, snapshot_protected_files  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.risk_fusion import calibrate_weights_and_tau  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from src.utils.leakage import DataSplit  # noqa: E402

OUT_DIR = ROOT / "results/v6/lodo"
SEEDS = (11, 22, 42)

# Map each LODO target to the two single-source experiments whose source partitions we reuse
# and whose target digest provides the exact paired comparison cohort.
LODO_SPECS = {
    "LODO_CIC": {"target": "cic", "src_exps": ("E3", "E5"), "target_ref_exp": "E3"},
    "LODO_UNSW": {"target": "unsw", "src_exps": ("E1", "E6"), "target_ref_exp": "E1"},
    "LODO_TON": {"target": "ton", "src_exps": ("E2", "E4"), "target_ref_exp": "E2"},
}


def _sample_balanced(df_raw: pd.DataFrame, y: np.ndarray, n_take: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(df_raw))
    if len(idx_all) > n_take:
        idx_all = np.sort(rng.choice(idx_all, size=n_take, replace=False))
    return df_raw.iloc[idx_all][FEATURES_6].to_numpy(dtype=np.float64), np.asarray(y[idx_all], dtype=int)


def run_lodo_one(lodo_name: str, seed: int) -> dict:
    part_path = OUT_DIR / f"partials/{lodo_name}_s{seed}.json"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    if part_path.exists():
        return json.loads(part_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    spec = LODO_SPECS[lodo_name]
    src_a_exp, src_b_exp = spec["src_exps"]
    tgt_ref_exp = spec["target_ref_exp"]

    bundles_needed = {}
    for exp, src, tgt, s, bundle, test in iter_all_18_bundles():
        if s == seed and exp in (src_a_exp, src_b_exp, tgt_ref_exp):
            bundles_needed[exp] = (bundle, test)

    b_a, _ = bundles_needed[src_a_exp]
    b_b, _ = bundles_needed[src_b_exp]
    _, tgt_test = bundles_needed[tgt_ref_exp]

    # Verify semantic feature order compatibility
    for b in (b_a, b_b):
        assert list(b["s_train"].raw.columns) == FEATURES_6
    assert list(tgt_test.raw.columns) == FEATURES_6

    # Domain-balanced 50/50 source training (40,000 per source = 80,000 total), calibration (8,000 each), selection (8,000 each)
    X_tr_a, y_tr_a = _sample_balanced(b_a["s_train"].raw, b_a["s_train"].y, 40000, seed * 10 + 1)
    X_tr_b, y_tr_b = _sample_balanced(b_b["s_train"].raw, b_b["s_train"].y, 40000, seed * 10 + 2)
    X_tr = np.vstack([X_tr_a, X_tr_b])
    y_tr = np.concatenate([y_tr_a, y_tr_b])

    X_cal_a, y_cal_a = _sample_balanced(b_a["s_val"].raw, b_a["s_val"].y, 8000, seed * 10 + 3)
    X_cal_b, y_cal_b = _sample_balanced(b_b["s_val"].raw, b_b["s_val"].y, 8000, seed * 10 + 4)
    X_cal = np.vstack([X_cal_a, X_cal_b])
    y_cal = np.concatenate([y_cal_a, y_cal_b])

    X_sel_a, y_sel_a = _sample_balanced(b_a["s_fval"].raw, b_a["s_fval"].y, 8000, seed * 10 + 5)
    X_sel_b, y_sel_b = _sample_balanced(b_b["s_fval"].raw, b_b["s_fval"].y, 8000, seed * 10 + 6)
    X_sel_raw = pd.DataFrame(np.vstack([X_sel_a, X_sel_b]), columns=FEATURES_6)
    y_sel = np.concatenate([y_sel_a, y_sel_b])

    # Fit preprocessing on combined source training only
    imp = SimpleImputer(strategy="median").fit(X_tr)
    sc = RobustScaler().fit(imp.transform(X_tr))
    X_tr_s = sc.transform(imp.transform(X_tr)).astype(np.float32)
    X_cal_s = sc.transform(imp.transform(X_cal)).astype(np.float32)
    X_sel_s = sc.transform(imp.transform(X_sel_raw.to_numpy(dtype=np.float64))).astype(np.float32)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    ).fit(X_tr_s, y_tr)

    # Fit isotonic probability calibration on source calibration split
    p_cal_raw = clf.predict_proba(X_cal_s)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_cal_raw, y_cal)

    # Fit KNN domain reference on up to 50,000 source training rows
    rng_ref = np.random.default_rng(seed + 500)
    ref_idx = rng_ref.choice(len(X_tr_s), size=min(50000, len(X_tr_s)), replace=False)
    nn = NearestNeighbors(n_neighbors=5, algorithm="auto", n_jobs=1).fit(X_tr_s[ref_idx])
    ref_dists, _ = nn.kneighbors(X_tr_s[ref_idx[: min(5000, len(ref_idx))]])
    dom_scale = float(np.quantile(ref_dists.mean(axis=1), 0.99))
    dom_scale = max(dom_scale, 1e-6)

    # Select decision threshold on source selection split at <= 5% source FPR cap
    p_sel = iso.predict(clf.predict_proba(X_sel_s)[:, 1])
    best_thr, best_rec, best_fpr = 0.5, -1.0, 1.0
    for thr in np.unique(np.quantile(p_sel, np.linspace(0.05, 0.995, 150))):
        pred = (p_sel >= thr).astype(int)
        ben = y_sel == 0
        atk = y_sel == 1
        fpr = float(pred[ben].mean()) if ben.any() else 0.0
        rec = float(pred[atk].mean()) if atk.any() else 0.0
        if fpr <= 0.05 and (rec > best_rec or (rec == best_rec and fpr < best_fpr)):
            best_thr, best_rec, best_fpr = float(thr), rec, fpr

    # Fit risk fusion weights & tau on source selection split with explicit keyword args (hard=..., correct=...)
    val = b_a["system"].val
    v_sel, hard_sel = val.score(X_sel_raw)
    u_sel = uncertainty(p_sel)
    d_sel_raw, _ = nn.kneighbors(X_sel_s)
    d_sel = np.clip(d_sel_raw.mean(axis=1) / dom_scale, 0.0, 1.0)
    pred_sel = (p_sel >= best_thr).astype(int)
    s_sel_split = DataSplit(name=lodo_name, role="source_val", X=X_sel_s, y=y_sel, raw=X_sel_raw)
    cal_out = calibrate_weights_and_tau(
        U=u_sel,
        D=d_sel,
        V=v_sel,
        hard=hard_sel,
        correct=(pred_sel == y_sel),
        s_val=s_sel_split,
        target_coverage=0.80,
    )
    weights, tau = cal_out["weights"], float(cal_out["tau"])

    # Evaluate on frozen target cohort (labels never touched before this step)
    tgt_raw = tgt_test.raw
    y_tgt = np.asarray(tgt_test.y, dtype=int)
    X_tgt_s = sc.transform(imp.transform(tgt_raw[FEATURES_6].to_numpy(dtype=np.float64))).astype(np.float32)
    p_tgt = iso.predict(clf.predict_proba(X_tgt_s)[:, 1])
    pred_tgt = (p_tgt >= best_thr).astype(int)
    v_tgt, hard_tgt = val.score(tgt_raw)
    u_tgt = uncertainty(p_tgt)
    d_tgt_raw, _ = nn.kneighbors(X_tgt_s)
    d_tgt = np.clip(d_tgt_raw.mean(axis=1) / dom_scale, 0.0, 1.0)
    r_tgt = weights[0] * u_tgt + weights[1] * d_tgt + weights[2] * v_tgt
    acc_tgt = (r_tgt <= tau) & (~hard_tgt)

    atk = y_tgt == 1
    ben = y_tgt == 0
    ungated_f1 = float(f1_score(y_tgt, pred_tgt, average="macro", zero_division=0))
    ungated_rec = float(pred_tgt[atk].mean())
    ungated_fpr = float(pred_tgt[ben].mean())
    coverage = float(acc_tgt.mean())
    auto_rec = float((pred_tgt[atk] & acc_tgt[atk]).mean())
    acc_err = float((pred_tgt[acc_tgt] != y_tgt[acc_tgt]).mean()) if acc_tgt.any() else float("nan")
    acc_ben = acc_tgt & ben
    acc_fpr = float(pred_tgt[acc_ben].mean()) if acc_ben.any() else float("nan")

    res = {
        "lodo_experiment": lodo_name,
        "target_dataset": spec["target"],
        "source_datasets": "+".join(src_a_exp + "+" + src_b_exp),
        "single_source_refs": f"{src_a_exp},{src_b_exp}",
        "seed": int(seed),
        "train_rows": int(len(X_tr)),
        "target_rows": int(len(y_tgt)),
        "threshold": float(best_thr),
        "tau": float(tau),
        "w_u": float(weights[0]),
        "w_d": float(weights[1]),
        "w_v": float(weights[2]),
        "ungated_macro_f1": ungated_f1,
        "ungated_attack_recall": ungated_rec,
        "ungated_fpr": ungated_fpr,
        "coverage": coverage,
        "auto_attack_recall": auto_rec,
        "accepted_error": acc_err,
        "accepted_fpr": acc_fpr,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    part_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before = snapshot_protected_files()
    t0 = time.perf_counter()
    tasks = [(name, seed) for name in LODO_SPECS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        futs = {pool.submit(run_lodo_one, name, seed): (name, seed) for name, seed in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(f"[LODO-V6] {r['lodo_experiment']} s={r['seed']} F1={r['ungated_macro_f1']:.4f} Rec={r['ungated_attack_recall']:.4f} FPR={r['ungated_fpr']:.4f} ({r['elapsed_s']}s)", flush=True)

    df = pd.DataFrame(rows).sort_values(["lodo_experiment", "seed"])
    df.to_csv(OUT_DIR / "lodo_runs_all9.csv", index=False)

    # Compare against single-source V4/V5 baselines from results/v5/tables/classifier_by_direction.csv (R0)
    summary = (
        df.groupby(["lodo_experiment", "target_dataset", "single_source_refs"], as_index=False)[
            ["ungated_macro_f1", "ungated_attack_recall", "ungated_fpr", "coverage", "auto_attack_recall", "accepted_error", "accepted_fpr"]
        ]
        .mean()
    )
    summary.to_csv(OUT_DIR / "lodo_summary.csv", index=False)

    v5_cls = pd.read_csv(ROOT / "results/v5/tables/classifier_comparison.csv")
    r0 = v5_cls[v5_cls["arm"] == "R0"]
    comp_rows = []
    for _, srow in summary.iterrows():
        refs = srow["single_source_refs"].split(",")
        sub = r0[r0["experiment"].isin(refs)]
        best_single_rec = float(sub.groupby("experiment")["recall"].mean().max()) if "recall" in sub.columns else float("nan")
        mean_single_rec = float(sub["recall"].mean()) if "recall" in sub.columns else float("nan")
        mean_single_f1 = float(sub["macro_f1"].mean()) if "macro_f1" in sub.columns else float("nan")
        comp_rows.append(
            {
                "lodo_experiment": srow["lodo_experiment"],
                "target_dataset": srow["target_dataset"],
                "lodo_macro_f1": float(srow["ungated_macro_f1"]),
                "mean_single_source_macro_f1": mean_single_f1,
                "delta_f1_vs_mean_single": float(srow["ungated_macro_f1"]) - mean_single_f1,
                "lodo_attack_recall": float(srow["ungated_attack_recall"]),
                "mean_single_source_recall": mean_single_rec,
                "best_single_source_recall": best_single_rec,
                "lodo_fpr": float(srow["ungated_fpr"]),
            }
        )
    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "lodo_vs_single_source.csv", index=False)

    assert before == snapshot_protected_files(), "Protected files changed!"
    print(f"[LODO-V6] Finished 9 LODO runs in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
