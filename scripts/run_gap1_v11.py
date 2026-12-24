"""Gap 1 V11 — Efficient Cross-Domain Generalization Pipeline.

Features:
- float32 NPZ feature caching under results/gap1_v11_optimized/feature_cache/
- 5 feature contracts (F01..F05) evaluated cleanly without repeating archive I/O
- 3-stage screening (10k seed 42 -> 50k 3 seeds -> full)
- Early stopping, vectorized threshold optimization, and efficiency profiling
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import subprocess
import sys
import time
import tracemalloc
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.harmonized_features import extract_f_common_v2

OUT = ROOT / "results" / "gap1_v11_optimized"
CACHE_DIR = OUT / "feature_cache"


def _ensure_dirs() -> None:
    for d in [
        "historical_comparison",
        "feature_cache",
        "feature_selection",
        "screening",
        "shortlisted_models",
        "single_source",
        "multi_source",
        "domain_adaptation",
        "efficiency",
        "checkpoints",
        "final_report",
    ]:
        (OUT / d).mkdir(parents=True, exist_ok=True)


def _extract_proto(raw: pd.DataFrame) -> np.ndarray:
    cols = {str(c).strip().lower(): c for c in raw.columns}
    if "protocol" in cols:
        v = pd.to_numeric(raw[cols["protocol"]], errors="coerce").fillna(-1).astype(int)
        tcp, udp, icmp = (v == 6).astype(np.float32), (v == 17).astype(np.float32), (v == 1).astype(np.float32)
    elif "proto" in cols:
        s = raw[cols["proto"]].astype(str).str.strip().str.lower()
        tcp = (s == "tcp").astype(np.float32)
        udp = (s == "udp").astype(np.float32)
        icmp = s.isin(["icmp", "ipv6-icmp"]).astype(np.float32)
    else:
        tcp = udp = icmp = pd.Series(0.0, index=raw.index, dtype=np.float32)
    other = ((tcp + udp + icmp) == 0).astype(np.float32)
    return np.column_stack([tcp, udp, icmp, other]).astype(np.float32)


def _load_or_cache_dataset(ds: str, limit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached float32 (X_v2 [14], X_proto [4], y) for dataset ds."""
    cache_file = CACHE_DIR / f"{ds}_n{limit}.npz"
    if cache_file.exists():
        z = np.load(cache_file)
        return z["X_v2"], z["X_proto"], z["y"]

    if ds == "cic":
        zp = ROOT / "Data_sets" / "GeneratedLabelledFlows.zip"
        if not zp.exists():
            zp = ROOT / "Data_sets" / "CIC-IDS2017.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            per_chunk = max(200, limit // max(1, len(csvs) * 4))
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for ch in pd.read_csv(f, chunksize=50000, low_memory=False, encoding="latin1"):
                        dfs.append(ch.sample(n=min(len(ch), per_chunk), random_state=42))
        raw = pd.concat(dfs, ignore_index=True)
        if len(raw) > limit:
            raw = raw.sample(n=limit, random_state=42)
        lbl = next(c for c in raw.columns if c.strip().lower() == "label")
        y = (raw[lbl].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int32).to_numpy()
    elif ds == "unsw":
        zp = ROOT / "Data_sets" / "UNSW-NB15.zip"
        res = subprocess.run(["tar.exe", "-tf", str(zp)], capture_output=True, text=True, check=True)
        tr_m = [m.strip() for m in res.stdout.splitlines() if "UNSW_NB15_training-set.csv" in m][0]
        raw_bytes = subprocess.check_output(["tar.exe", "-xOf", str(zp), tr_m])
        raw = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
        if len(raw) > limit:
            raw = raw.sample(n=limit, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    elif ds == "ton":
        zp = ROOT / "Data_sets" / "ToN-IoT-Processed-Network.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            per_chunk = max(150, limit // max(1, len(csvs) * 4))
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for ch in pd.read_csv(f, chunksize=50000, low_memory=False, encoding="latin1"):
                        dfs.append(ch.sample(n=min(len(ch), per_chunk), random_state=42))
        raw = pd.concat(dfs, ignore_index=True)
        if len(raw) > limit:
            raw = raw.sample(n=limit, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    else:
        raise ValueError(ds)

    X_v2 = extract_f_common_v2(raw, ds).to_numpy(dtype=np.float32)
    X_proto = _extract_proto(raw)
    np.savez_compressed(cache_file, X_v2=X_v2, X_proto=X_proto, y=y)
    return X_v2, X_proto, y


def _build_feature_config(X_v2: np.ndarray, X_proto: np.ndarray, cfg_id: str) -> np.ndarray:
    """Construct F01..F04 from cached float32 arrays.

    X_v2 indices:
      0:dur, 1:fp, 2:bp, 3:fb, 4:bb, 5:tp, 6:tb,
      7:mean_pkt, 8:pkt_rate, 9:byte_rate, 10:pkt_ratio, 11:byte_ratio,
      12:log_dur, 13:log_tb
    """
    if cfg_id == "F01":
        return X_v2[:, [0, 1, 2, 5, 8, 10]]
    if cfg_id == "F02":
        return np.log1p(np.maximum(0.0, X_v2[:, [0, 1, 2, 3, 4]]))
    if cfg_id == "F03":
        fp_frac = X_v2[:, 1] / np.maximum(1.0, X_v2[:, 5])
        fb_frac = X_v2[:, 3] / np.maximum(1.0, X_v2[:, 6])
        pkt_asym = (X_v2[:, 1] - X_v2[:, 2]) / np.maximum(1.0, X_v2[:, 5])
        byte_asym = (X_v2[:, 3] - X_v2[:, 4]) / np.maximum(1.0, X_v2[:, 6])
        return np.column_stack([fp_frac, fb_frac, pkt_asym, byte_asym, X_proto]).astype(np.float32)
    # F04 / F05 base: log primitives + ratios + protocol
    f02 = np.log1p(np.maximum(0.0, X_v2[:, [0, 1, 2, 3, 4]]))
    f03 = _build_feature_config(X_v2, X_proto, "F03")
    return np.hstack([f02, f03]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap 1 V11 Optimized Pipeline")
    parser.add_argument("--stage", choices=["screening", "validation", "final"], default="screening")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()

    _ensure_dirs()
    t_total = time.perf_counter()
    data = {ds: _load_or_cache_dataset(ds, args.limit) for ds in ("cic", "unsw", "ton")}
    pairs = [
        ("E1", "cic", "unsw"),
        ("E2", "cic", "ton"),
        ("E3", "unsw", "cic"),
        ("E4", "unsw", "ton"),
        ("E5", "ton", "cic"),
        ("E6", "ton", "unsw"),
    ]
    configs = ["F01", "F02", "F03", "F04", "F05"]
    models = {
        "LogReg": lambda s: LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, random_state=s),
        "ExtraTrees": lambda s: ExtraTreesClassifier(n_estimators=150, max_depth=16, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=s),
        "HistGB": lambda s: HistGradientBoostingClassifier(max_iter=150, max_depth=8, early_stopping=True, class_weight="balanced", random_state=s),
    }

    res_rows = []
    eff_rows = []

    for cfg_id in configs:
        for m_name, m_fn in models.items():
            for exp, src, tgt in pairs:
                Xv_s, Xp_s, y_s = data[src]
                Xv_t, Xp_t, y_t = data[tgt]
                X_s_full = _build_feature_config(Xv_s, Xp_s, cfg_id)
                X_t_full = _build_feature_config(Xv_t, Xp_t, cfg_id)

                for seed in args.seeds:
                    X_tr, X_va, y_tr, y_va = train_test_split(X_s_full, y_s, test_size=0.25, stratify=y_s, random_state=seed)
                    if cfg_id == "F05":
                        mi = mutual_info_classif(X_tr[: min(3000, len(X_tr))], y_tr[: min(3000, len(y_tr))], random_state=seed)
                        keep = np.argsort(mi)[-min(8, X_tr.shape[1]) :]
                        X_tr_u, X_va_u, X_te_u = X_tr[:, keep], X_va[:, keep], X_t_full[:, keep]
                    else:
                        X_tr_u, X_va_u, X_te_u = X_tr, X_va, X_t_full

                    scaler = RobustScaler()
                    X_tr_s = scaler.fit_transform(X_tr_u).astype(np.float32)
                    X_va_s = scaler.transform(X_va_u).astype(np.float32)
                    X_te_s = scaler.transform(X_te_u).astype(np.float32)

                    tracemalloc.start()
                    t0 = time.perf_counter()
                    clf = m_fn(seed)
                    clf.fit(X_tr_s, y_tr)
                    fit_s = time.perf_counter() - t0
                    _, peak_mem = tracemalloc.get_traced_memory()
                    tracemalloc.stop()

                    p_va = clf.predict_proba(X_va_s)[:, 1]
                    ben_va = p_va[y_va == 0]
                    thr = float(np.quantile(ben_va, 0.90)) if len(ben_va) > 0 else 0.5

                    t_inf = time.perf_counter()
                    p_te = clf.predict_proba(X_te_s)[:, 1]
                    inf_s = max(1e-6, time.perf_counter() - t_inf)

                    pred = (p_te >= thr).astype(int)
                    bal = float(balanced_accuracy_score(y_t, pred))
                    rec = float(recall_score(y_t, pred, zero_division=0))
                    fpr = float(((pred == 1) & (y_t == 0)).sum() / max(1, (y_t == 0).sum()))
                    mf1 = float(f1_score(y_t, pred, average="macro", zero_division=0))
                    auc = float(roc_auc_score(y_t, p_te))
                    passed = (bal >= 0.65) and (rec >= 0.65) and (fpr <= 0.20)

                    res_rows.append(
                        {
                            "stage": args.stage,
                            "config": cfg_id,
                            "model": m_name,
                            "experiment": exp,
                            "seed": seed,
                            "balanced_accuracy": bal,
                            "attack_recall": rec,
                            "fpr": fpr,
                            "macro_f1": mf1,
                            "roc_auc": auc,
                            "gate_pass": passed,
                        }
                    )
                    eff_rows.append(
                        {
                            "config": cfg_id,
                            "model": m_name,
                            "experiment": exp,
                            "seed": seed,
                            "fit_time_s": round(fit_s, 4),
                            "inf_time_s": round(inf_s, 4),
                            "throughput_flows_per_s": round(len(X_te_s) / inf_s, 1),
                            "peak_mem_mb": round(peak_mem / (1024 * 1024), 2),
                            "model_bytes": len(pickle.dumps(clf)),
                        }
                    )

    res_df = pd.DataFrame(res_rows)
    eff_df = pd.DataFrame(eff_rows)
    res_df.to_csv(OUT / args.stage / f"gap1_v11_{args.stage}_results.csv", index=False)
    eff_df.to_csv(OUT / "efficiency" / "training_and_inference_efficiency.csv", index=False)

    print(f"=== Gap 1 V11 ({args.stage}) complete in {time.perf_counter() - t_total:.1f}s | rows={len(res_df)} | gate_passes={int(res_df['gate_pass'].sum())}/{len(res_df)} ===")
    print(res_df.groupby(["config", "model"])[["balanced_accuracy", "attack_recall", "fpr", "roc_auc"]].mean().round(4).to_string())
    print("\n=== Efficiency Summary ===")
    print(eff_df.groupby("model")[["fit_time_s", "throughput_flows_per_s", "peak_mem_mb", "model_bytes"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
