"""Fresh F_COMMON_V2 classifier feasibility test across E1-E6 (3 original datasets).

Streams clean labeled samples from CIC-IDS2017.zip, UNSW-NB15.zip, and
ToN-IoT-Processed-Network.zip into the 14-feature F_COMMON_V2 contract,
fits ExtraTrees + HistGradientBoosting strictly on source training data
(with RobustScaler), calibrates threshold on source val (FPR <= 0.10),
and evaluates E1-E6 on untouched target samples.
"""

from __future__ import annotations

import io
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.harmonized_features import extract_f_common_v2

OUT = ROOT / "results" / "root_cause_fix" / "f_common_v2"


def _load_sample(ds: str, max_rows: int = 30000) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(42)
    if ds == "cic":
        zp = ROOT / "Data_sets" / "CIC-IDS2017.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for chunk in pd.read_csv(f, chunksize=50000, low_memory=False):
                        dfs.append(chunk.sample(n=min(len(chunk), 600), random_state=42))
        raw = pd.concat(dfs, ignore_index=True).sample(n=max_rows, random_state=42) if sum(len(d) for d in dfs) > max_rows else pd.concat(dfs, ignore_index=True)
        lbl_col = next(c for c in raw.columns if c.strip().lower() == "label")
        y = (raw[lbl_col].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()
        return extract_f_common_v2(raw, "cic"), y

    if ds == "unsw":
        zp = ROOT / "Data_sets" / "UNSW-NB15.zip"
        res = subprocess.run(["tar.exe", "-tf", str(zp)], capture_output=True, text=True, check=True)
        tr_m = [m.strip() for m in res.stdout.splitlines() if "UNSW_NB15_training-set.csv" in m][0]
        raw_bytes = subprocess.check_output(["tar.exe", "-xOf", str(zp), tr_m])
        raw = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False).sample(n=max_rows, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(int).to_numpy()
        return extract_f_common_v2(raw, "unsw"), y

    if ds == "ton":
        zp = ROOT / "Data_sets" / "ToN-IoT-Processed-Network.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for chunk in pd.read_csv(f, chunksize=50000, low_memory=False):
                        dfs.append(chunk.sample(n=min(len(chunk), 400), random_state=42))
        raw = pd.concat(dfs, ignore_index=True)
        if len(raw) > max_rows:
            raw = raw.sample(n=max_rows, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(int).to_numpy()
        return extract_f_common_v2(raw, "ton"), y

    raise ValueError(ds)


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {ds: _load_sample(ds, max_rows=30000) for ds in ("cic", "unsw", "ton")}
    for ds, (X, y) in data.items():
        print(f"[loaded] {ds}: rows={len(X)}, cols={X.shape[1]}, attack_rate={y.mean():.4f}")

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
        X_s, y_s = data[src]
        X_t, y_t = data[tgt]
        X_tr, X_va, y_tr, y_va = train_test_split(X_s, y_s, test_size=0.25, stratify=y_s, random_state=42)
        scaler = RobustScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_t_s = scaler.transform(X_t)

        for name, clf in [
            ("ExtraTrees_F_COMMON_V2", ExtraTreesClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=42)),
            ("HistGB_F_COMMON_V2", HistGradientBoostingClassifier(max_iter=200, max_depth=8, class_weight="balanced", random_state=42)),
        ]:
            clf.fit(X_tr_s, y_tr)
            p_va = clf.predict_proba(X_va_s)[:, 1]
            ben_va = p_va[y_va == 0]
            thr = float(np.quantile(ben_va, 0.90)) if len(ben_va) > 0 else 0.5
            p_t = clf.predict_proba(X_t_s)[:, 1]
            pred_t = (p_t >= thr).astype(int)
            bal = float(balanced_accuracy_score(y_t, pred_t))
            rec = float(recall_score(y_t, pred_t, zero_division=0))
            fpr = float(((pred_t == 1) & (y_t == 0)).sum() / max(1, (y_t == 0).sum()))
            mf1 = float(f1_score(y_t, pred_t, average="macro", zero_division=0))
            auc = float(roc_auc_score(y_t, p_t))
            passed = (bal >= 0.65) and (rec >= 0.65) and (fpr <= 0.20)
            rows.append(
                {
                    "experiment": exp,
                    "source": src,
                    "target": tgt,
                    "model": name,
                    "balanced_accuracy": bal,
                    "attack_recall": rec,
                    "fpr": fpr,
                    "macro_f1": mf1,
                    "roc_auc": auc,
                    "gate_pass": passed,
                }
            )
            print(f"[{exp}] {name}: bal={bal:.4f}, rec={rec:.4f}, fpr={fpr:.4f}, auc={auc:.4f}, pass={passed}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "f_common_v2_feasibility.csv", index=False)
    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
