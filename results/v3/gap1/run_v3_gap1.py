"""Gap 1 V3 — Full 6-Direction Cross-Benchmark Evaluation (E2, E4, E5, E6 + WITHIN_ToN).

Uses the 23 CRC-verified ToN-IoT network CSVs (results/v3/gap1/network_only.yaml)
and verified 6-feature mapping (results/v3/gap1/feature_mapping_v3.yaml).
Preserves all 164 protected files, models, and existing E1/E3 tables.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.data.feature_mapping import (  # noqa: E402
    harmonise,
    load_mapping,
    make_labels,
    resolve_common_features,
)
from src.data.ingestion import load_dataset  # noqa: E402
from src.data.preprocessing import build_source_four_way  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.domain_score import KNNDomainScore  # noqa: E402
from src.defense.risk_fusion import calibrate_weights_and_tau  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from scripts.run_gap_evidence import select_source_threshold  # noqa: E402
from src.defense.selective_gate import evaluate_selective  # noqa: E402
from src.evaluation.metrics import classification_metrics  # noqa: E402
from src.models.calibration import ProbCalibrator  # noqa: E402
from src.monitoring.population_drift import psi  # noqa: E402
from src.qacs import QACSConfig, QACSIDS  # noqa: E402
from src.utils.io import load_yaml  # noqa: E402
from src.utils.leakage import AUDIT, leakage_report  # noqa: E402
from src.utils.run_evidence import configured_forest  # noqa: E402

V3_G1_DIR = ROOT / "results/v3/gap1"
SEEDS = (11, 22, 42)
TON_PAIRS = {
    "E2": ("cic", "ton"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}
FEATURES_6 = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected_files() -> dict:
    protected = {}
    for top in ("src", "scripts", "configs", "docs", "models", "tests"):
        base = ROOT / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                protected[p.relative_to(ROOT).as_posix()] = {
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return protected


def load_or_cache_harmonised() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    cache_dir = V3_G1_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg = load_yaml(V3_G1_DIR / "network_only.yaml")
    mapping = load_mapping(V3_G1_DIR / "feature_mapping_v3.yaml")
    prim_cols = resolve_common_features(mapping, ["cic", "unsw", "ton"])

    roles = {
        "cic": ("cic", "archive_members", 200000),
        "unsw_src": ("unsw", "source_archive_members", None),
        "unsw_tgt": ("unsw", "target_archive_members", None),
        "ton": ("ton", "archive_members", 200000),
    }

    out = {}
    for key, (ds_name, member_key, max_rows) in roles.items():
        pq = cache_dir / f"{key}.parquet"
        yp = cache_dir / f"{key}_y.npy"
        if pq.exists() and yp.exists():
            out[key] = (pd.read_parquet(pq), np.load(yp))
            print(f"Loaded cached {key}: {out[key][0].shape}", flush=True)
            continue

        t0 = time.perf_counter()
        members = ds_cfg["datasets"][ds_name][member_key]
        raw_df = load_dataset(
            ds_cfg["datasets"][ds_name]["dir"],
            members=members,
            max_rows=max_rows,
            seed=42,
        )
        X_harm = harmonise(raw_df, ds_name, mapping, prim_cols)
        X_harm = X_harm[FEATURES_6].copy()
        y = make_labels(raw_df, ds_name, mapping)
        X_harm.to_parquet(pq, index=False)
        np.save(yp, y)
        out[key] = (X_harm, y)
        print(f"Loaded & cached {key} in {time.perf_counter() - t0:.1f}s: {X_harm.shape}", flush=True)
    return out


def select_threshold_with_fallback(y_val: np.ndarray, p_val: np.ndarray, max_fpr: float) -> tuple[float, bool]:
    try:
        return float(select_source_threshold(y_val, p_val, max_fpr=max_fpr, objective="macro_f1")), False
    except ValueError:
        from sklearn.metrics import f1_score
        labels = np.asarray(y_val, dtype=int)
        probs = np.asarray(p_val, dtype=float)
        best_thr, best_fpr, best_f1 = 1.0, 1.0, -1.0
        for thr in np.concatenate([np.linspace(0.991, 0.999, 9), [1.0]]):
            pred = probs >= thr
            tn = int(((labels == 0) & (~pred)).sum())
            fp = int(((labels == 0) & pred).sum())
            fpr = fp / max(tn + fp, 1)
            f1m = float(f1_score(labels, pred, average="macro", zero_division=0))
            if fpr <= max_fpr and f1m > best_f1:
                best_thr, best_f1 = float(thr), f1m
                best_fpr = fpr
        if best_f1 >= 0:
            return best_thr, True
        return 1.0, True


def run_one_pair(
    exp: str,
    src_name: str,
    tgt_name: str,
    X_src: pd.DataFrame,
    y_src: np.ndarray,
    X_tgt: pd.DataFrame,
    y_tgt: np.ndarray,
    seed: int,
    model_cfg: dict,
    exp_cfg: dict,
) -> dict:
    run_dir = V3_G1_DIR / "runs" / f"{exp}_s{seed}"
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        print(f"Loaded cached {exp} seed={seed}", flush=True)
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    AUDIT.clear()
    pipe, s_train, s_cal, s_sel, s_fval = build_source_four_way(
        X_src, y_src, FEATURES_6, [], seed=seed, train_size=0.6, cal_size=0.1, sel_size=0.1
    )

    rf = configured_forest(model_cfg, seed)
    rf.fit(s_train.X, s_train.y)

    cal_method = exp_cfg.get("calibration", {}).get("method", "isotonic")
    p_cal_raw = rf.predict_proba(s_cal.X)[:, 1]
    calibrator = ProbCalibrator(method=cal_method).fit(p_cal_raw, s_cal.y, s_cal)

    p_sel = calibrator.predict(rf.predict_proba(s_sel.X)[:, 1])
    fpr_cap = float(exp_cfg.get("source_fpr_cap", 0.05))
    threshold, used_fallback = select_threshold_with_fallback(s_sel.y, p_sel, max_fpr=fpr_cap)

    risk_cfg = exp_cfg.get("risk", {})
    domain = KNNDomainScore(
        k=int(risk_cfg.get("knn_k", 5)),
        max_ref=int(risk_cfg.get("max_ref", 50000)),
        seed=seed,
    ).fit(s_train, s_sel)

    validator = ConstraintValidator(str(ROOT / "configs/constraints.yaml"))
    U_sel = uncertainty(p_sel)
    D_sel = domain.score(s_sel.X)
    V_sel, hard_sel = validator.score(s_sel.raw)
    correct_sel = ((p_sel >= threshold).astype(int) == s_sel.y)

    risk_fit = calibrate_weights_and_tau(
        U_sel,
        D_sel,
        V_sel,
        correct_sel,
        hard_sel,
        target_coverage=float(risk_cfg.get("target_coverage", 0.8)),
        step=float(risk_cfg.get("simplex_step", 0.1)),
        s_val=s_sel,
    )

    cfg = QACSConfig(
        weights=tuple(float(x) for x in risk_fit["weights"]),
        tau=float(risk_fit["tau"]),
        tau_e=float(risk_fit["tau"]),
        threshold=threshold,
    )
    system = QACSIDS(pipe, rf, calibrator, uncertainty, domain, validator, cfg)

    # Save frozen bundle
    run_dir = V3_G1_DIR / "runs" / f"{exp}_s{seed}"
    system.save_bundle(
        run_dir / "model",
        metadata={"experiment": exp, "source": src_name, "target": tgt_name, "seed": seed},
    )
    leakage_report(run_dir / "leakage_audit.json")
    audit_dict = json.loads((run_dir / "leakage_audit.json").read_text(encoding="utf-8"))

    # Within-domain evaluation on s_fval
    dec_fval = system.decide(s_fval.raw)
    fval_cls = classification_metrics(s_fval.y, dec_fval["p"], thr=threshold)
    fval_sel = evaluate_selective(s_fval.y, dec_fval["p"], dec_fval["R"], dec_fval["hard_invalid"], tau=cfg.tau, threshold=threshold)

    # Target evaluation (strictly zero-shot)
    dec_tgt = system.decide(X_tgt)
    tgt_cls = classification_metrics(y_tgt, dec_tgt["p"], thr=threshold)
    tgt_sel = evaluate_selective(y_tgt, dec_tgt["p"], dec_tgt["R"], dec_tgt["hard_invalid"], tau=cfg.tau, threshold=threshold)

    psi_vals = [psi(s_train.raw[c].to_numpy(), X_tgt[c].to_numpy()) for c in FEATURES_6]
    ks_vals = [float(stats.ks_2samp(s_train.raw[c].to_numpy(), X_tgt[c].to_numpy())[0]) for c in FEATURES_6]

    print(
        f"Finished {exp} ({src_name}->{tgt_name}) seed={seed} in {time.perf_counter()-t0:.1f}s | "
        f"Macro-F1={tgt_cls['macro_f1']:.4f} | AttackRecall={tgt_cls['attack_recall']:.4f} | "
        f"Cov={tgt_sel['coverage']:.4f}",
        flush=True,
    )

    res_obj = {
        "within_row": {
            "experiment": f"WITHIN_{src_name.upper()}",
            "source": src_name,
            "target": src_name,
            "seed": seed,
            **fval_cls,
            **fval_sel,
            "decision_threshold": threshold,
            "threshold_fallback": used_fallback,
            "leakage_passed": bool(audit_dict["passed"]),
            "n_violations": len(audit_dict["violations"]),
        },
        "cross_row": {
            "experiment": exp,
            "source": src_name,
            "target": tgt_name,
            "seed": seed,
            **tgt_cls,
            **tgt_sel,
            "decision_threshold": threshold,
            "threshold_fallback": used_fallback,
            "mean_psi": float(np.mean(psi_vals)),
            "mean_ks": float(np.mean(ks_vals)),
            "leakage_passed": bool(audit_dict["passed"]),
            "n_violations": len(audit_dict["violations"]),
            "target_rows": int(len(y_tgt)),
        },
    }
    metrics_path.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    return res_obj


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p_values)
    p_sorted = np.asarray(p_values, dtype=np.float64)[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * (m - np.arange(m))))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


def run_all() -> None:
    for sub in ("tables", "figures", "manifests", "runs"):
        (V3_G1_DIR / sub).mkdir(parents=True, exist_ok=True)

    protected_before = snapshot_protected_files()
    model_cfg = load_yaml(ROOT / "configs/model_config.yaml")
    exp_cfg = load_yaml(ROOT / "configs/experiment_config.yaml")

    data = load_or_cache_harmonised()
    src_map = {"cic": data["cic"], "unsw": data["unsw_src"], "ton": data["ton"]}
    tgt_map = {"cic": data["cic"], "unsw": data["unsw_tgt"], "ton": data["ton"]}

    cross_rows = []
    within_rows = {}
    for exp, (src_name, tgt_name) in TON_PAIRS.items():
        X_src, y_src = src_map[src_name]
        X_tgt, y_tgt = tgt_map[tgt_name]
        for seed in SEEDS:
            res = run_one_pair(exp, src_name, tgt_name, X_src, y_src, X_tgt, y_tgt, seed, model_cfg, exp_cfg)
            cross_rows.append(res["cross_row"])
            wkey = (res["within_row"]["experiment"], seed)
            if wkey not in within_rows:
                within_rows[wkey] = res["within_row"]

    # Combine with existing 200-tree E1 & E3 from results/tables/main_results.csv
    orig_main = pd.read_csv(ROOT / "results/tables/main_results.csv")
    e1_e3 = orig_main[orig_main["experiment"].isin(["E1", "E3"])].copy()
    w_e1_e3 = orig_main[orig_main["experiment"].isin(["WITHIN_E1", "WITHIN_E3"])].copy()

    new_cross_df = pd.DataFrame(cross_rows)
    new_within_df = pd.DataFrame(list(within_rows.values()))

    common_cols = [
        "experiment", "source", "target", "seed", "accuracy", "precision", "recall",
        "f1", "macro_f1", "attack_recall", "fpr", "roc_auc", "pr_auc",
        "coverage", "selective_risk", "fpr_accepted", "attack_recall_accepted",
        "decision_threshold", "mean_psi", "mean_ks",
    ]
    all_cross = pd.concat([e1_e3[[c for c in common_cols if c in e1_e3.columns]], new_cross_df], ignore_index=True)
    all_within = pd.concat([w_e1_e3[[c for c in common_cols if c in w_e1_e3.columns]], new_within_df], ignore_index=True)

    all_cross.to_csv(V3_G1_DIR / "tables/gap1_6dir_results.csv", index=False)
    all_within.to_csv(V3_G1_DIR / "tables/gap1_within_results.csv", index=False)

    summary = (
        all_cross.groupby(["experiment", "source", "target"])[
            ["accuracy", "macro_f1", "attack_recall", "fpr", "roc_auc", "coverage", "selective_risk", "fpr_accepted"]
        ]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(V3_G1_DIR / "tables/gap1_6dir_summary.csv", index=False)

    # Full 6-direction H1 test (paired across the 6 directed pairs, averaging seeds per direction)
    w_means = {}
    for _, r in all_within.groupby("source")[["macro_f1", "attack_recall"]].mean().iterrows():
        w_means[_] = r.to_dict()
    dir_means = all_cross.groupby(["experiment", "source", "target"])[["macro_f1", "attack_recall"]].mean().reset_index()
    dir_means["within_macro_f1"] = dir_means["source"].map(lambda s: w_means[s]["macro_f1"])
    dir_means["macro_f1_drop"] = dir_means["macro_f1"] - dir_means["within_macro_f1"]

    w_stat, p_dir = stats.wilcoxon(dir_means["macro_f1_drop"].to_numpy(), alternative="less")

    # Seed-level paired test across all 18 (direction x seed) rows
    w_seed_lookup = all_within.set_index(["source", "seed"])["macro_f1"].to_dict()
    all_cross["within_macro_f1"] = [w_seed_lookup.get((r.source, r.seed), np.nan) for r in all_cross.itertuples()]
    valid_seed = all_cross.dropna(subset=["within_macro_f1"])
    ws_stat, p_seed = stats.wilcoxon(
        valid_seed["macro_f1"].to_numpy() - valid_seed["within_macro_f1"].to_numpy(),
        alternative="less",
    )

    h1_df = pd.DataFrame([
        {
            "test_level": "direction_means_6pairs",
            "n_pairs": int(len(dir_means)),
            "mean_within_macro_f1": float(dir_means["within_macro_f1"].mean()),
            "mean_cross_macro_f1": float(dir_means["macro_f1"].mean()),
            "mean_diff": float(dir_means["macro_f1_drop"].mean()),
            "wilcoxon_stat": float(w_stat),
            "p_raw": float(p_dir),
        },
        {
            "test_level": "seed_level_18runs_exploratory",
            "n_pairs": int(len(valid_seed)),
            "mean_within_macro_f1": float(valid_seed["within_macro_f1"].mean()),
            "mean_cross_macro_f1": float(valid_seed["macro_f1"].mean()),
            "mean_diff": float((valid_seed["macro_f1"] - valid_seed["within_macro_f1"]).mean()),
            "wilcoxon_stat": float(ws_stat),
            "p_raw": float(p_seed),
        },
    ])
    h1_df["p_holm"] = holm_adjust(h1_df["p_raw"].to_numpy())
    h1_df["significant_0_05"] = h1_df["p_raw"] < 0.05
    h1_df.to_csv(V3_G1_DIR / "tables/h1_6dir_statistical_results.csv", index=False)

    # 6-direction Macro-F1 bar chart
    fig, ax = plt.subplots(figsize=(8, 4.2))
    dm = dir_means.sort_values("experiment")
    labels = [f"{r.experiment}\n({r.source}->{r.target})" for r in dm.itertuples()]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, dm["within_macro_f1"], width=0.35, label="Within-Domain (Source Holdout)")
    ax.bar(x + 0.18, dm["macro_f1"], width=0.35, label="Cross-Benchmark (Zero-Shot)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Gap 1 V3: All 6 Cross-Benchmark Directions vs Within-Domain")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(V3_G1_DIR / "figures/cross_benchmark_6dir.png", dpi=150)
    plt.close(fig)

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files were modified!"
    (V3_G1_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 1 V3 (6/6 directions) complete!", flush=True)


if __name__ == "__main__":
    run_all()
