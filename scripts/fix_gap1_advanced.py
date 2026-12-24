"""Advanced Gap 1 pipeline under strict Protocol S (source-only) and Protocol U (unlabeled adaptation).

Creates separate outputs under results/advanced_v7/ without modifying historical artifacts:
- F_COMMON_V3C: 14 harmonized numerical features + verified Protocol one-hot (TCP/UDP/ICMP/OTHER)
- Protocol S: QuantileTransformer + HistGradientBoosting fitted strictly on source splits,
  Platt/sigmoid calibration on s_cal, thresholds selected on s_val under 5% and 10% FPR caps.
- Protocol U: Regularized CORAL covariance alignment + Saerens EM unsupervised prior adjustment
  using unlabeled target features only (zero target labels touched prior to final evaluation).
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.harmonized_features import extract_f_common_v2

OUT = ROOT / "results" / "advanced_v7"


def _extract_protocol_onehot(raw: pd.DataFrame, ds: str) -> pd.DataFrame:
    cols = {str(c).strip().lower(): c for c in raw.columns}
    if "protocol" in cols:
        vals = pd.to_numeric(raw[cols["protocol"]], errors="coerce").fillna(-1).astype(int)
        is_tcp = (vals == 6).astype(float)
        is_udp = (vals == 17).astype(float)
        is_icmp = (vals == 1).astype(float)
    elif "proto" in cols:
        s = raw[cols["proto"]].astype(str).str.strip().str.lower()
        is_tcp = (s == "tcp").astype(float)
        is_udp = (s == "udp").astype(float)
        is_icmp = s.isin(["icmp", "ipv6-icmp"]).astype(float)
    else:
        is_tcp = pd.Series(0.0, index=raw.index)
        is_udp = pd.Series(0.0, index=raw.index)
        is_icmp = pd.Series(0.0, index=raw.index)
    is_other = ((is_tcp + is_udp + is_icmp) == 0).astype(float)
    return pd.DataFrame(
        {
            "proto_tcp": is_tcp.to_numpy(dtype=np.float64),
            "proto_udp": is_udp.to_numpy(dtype=np.float64),
            "proto_icmp": is_icmp.to_numpy(dtype=np.float64),
            "proto_other": is_other.to_numpy(dtype=np.float64),
        }
    )


def _load_v3c(ds: str, max_rows: int = 36000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_cont [14], X_cat [4], y [N]) for dataset ds."""
    if ds == "cic":
        zp = ROOT / "Data_sets" / "GeneratedLabelledFlows.zip"
        if not zp.exists():
            zp = ROOT / "Data_sets" / "CIC-IDS2017.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for chunk in pd.read_csv(f, chunksize=50000, low_memory=False, encoding="latin1"):
                        dfs.append(chunk.sample(n=min(len(chunk), 750), random_state=42))
        raw = pd.concat(dfs, ignore_index=True)
        if len(raw) > max_rows:
            raw = raw.sample(n=max_rows, random_state=42)
        lbl_col = next(c for c in raw.columns if c.strip().lower() == "label")
        y = (raw[lbl_col].astype(str).str.strip().str.upper() != "BENIGN").astype(int).to_numpy()
    elif ds == "unsw":
        zp = ROOT / "Data_sets" / "UNSW-NB15.zip"
        res = subprocess.run(["tar.exe", "-tf", str(zp)], capture_output=True, text=True, check=True)
        tr_m = [m.strip() for m in res.stdout.splitlines() if "UNSW_NB15_training-set.csv" in m][0]
        raw_bytes = subprocess.check_output(["tar.exe", "-xOf", str(zp), tr_m])
        raw = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False).sample(n=max_rows, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    elif ds == "ton":
        zp = ROOT / "Data_sets" / "ToN-IoT-Processed-Network.zip"
        with zipfile.ZipFile(zp, "r") as zf:
            csvs = [m for m in zf.namelist() if m.lower().endswith(".csv")]
            dfs = []
            for m in csvs:
                with zf.open(m) as f:
                    for chunk in pd.read_csv(f, chunksize=50000, low_memory=False, encoding="latin1"):
                        dfs.append(chunk.sample(n=min(len(chunk), 450), random_state=42))
        raw = pd.concat(dfs, ignore_index=True)
        if len(raw) > max_rows:
            raw = raw.sample(n=max_rows, random_state=42)
        y = pd.to_numeric(raw["label"], errors="coerce").fillna(0).astype(int).to_numpy()
    else:
        raise ValueError(ds)

    X_cont = extract_f_common_v2(raw, ds).to_numpy(dtype=np.float64)
    X_cat = _extract_protocol_onehot(raw, ds).to_numpy(dtype=np.float64)
    return X_cont, X_cat, y


def _coral_align(X_s: np.ndarray, X_t_adapt: np.ndarray, reg: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit regularized CORAL whitening/recoloring transform on permitted data."""
    mu_s = np.mean(X_s, axis=0, keepdims=True)
    mu_t = np.mean(X_t_adapt, axis=0, keepdims=True)
    Xs_c = X_s - mu_s
    Xt_c = X_t_adapt - mu_t
    d = X_s.shape[1]
    cs = np.cov(Xs_c, rowvar=False) + reg * np.eye(d)
    ct = np.cov(Xt_c, rowvar=False) + reg * np.eye(d)
    es, vs = np.linalg.eigh(cs)
    et, vt = np.linalg.eigh(ct)
    es = np.maximum(es, reg)
    et = np.maximum(et, reg)
    cs_inv_sqrt = vs @ np.diag(es ** -0.5) @ vs.T
    ct_sqrt = vt @ np.diag(et ** 0.5) @ vt.T
    A = cs_inv_sqrt @ ct_sqrt
    return Xs_c @ A + mu_t, mu_t, A


def _em_prior_adjust(probs: np.ndarray, pi_s: float, tol: float = 1e-6, max_iter: int = 200) -> tuple[np.ndarray, float, int]:
    """Saerens et al. EM unsupervised label-shift prior adjustment."""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    pi_s = float(np.clip(pi_s, 1e-4, 1.0 - 1e-4))
    pi_t = pi_s
    it = 0
    for it in range(1, max_iter + 1):
        num = (pi_t / pi_s) * p
        den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
        post = num / np.maximum(den, 1e-12)
        new_pi = float(np.clip(np.mean(post), 1e-4, 1.0 - 1e-4))
        if abs(new_pi - pi_t) < tol:
            pi_t = new_pi
            break
        pi_t = new_pi
    num = (pi_t / pi_s) * p
    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p)
    return np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0), pi_t, it


def run_protocol(protocol: str, seeds: list[int]) -> pd.DataFrame:
    data = {ds: _load_v3c(ds) for ds in ("cic", "unsw", "ton")}
    pairs = [
        ("E1", "cic", "unsw"),
        ("E2", "cic", "ton"),
        ("E3", "unsw", "cic"),
        ("E4", "unsw", "ton"),
        ("E5", "ton", "cic"),
        ("E6", "ton", "unsw"),
    ]
    rows: list[dict] = []
    for exp, src, tgt in pairs:
        Xc_s, Xk_s, y_s = data[src]
        Xc_t, Xk_t, y_t = data[tgt]
        for seed in seeds:
            idx_s = np.arange(len(y_s))
            i_tr, i_tmp = train_test_split(idx_s, test_size=0.40, stratify=y_s, random_state=seed)
            i_cal, i_val = train_test_split(i_tmp, test_size=0.50, stratify=y_s[i_tmp], random_state=seed)

            idx_t = np.arange(len(y_t))
            i_t_adapt, i_t_eval = train_test_split(idx_t, test_size=0.50, stratify=y_t, random_state=seed)

            qt_s = QuantileTransformer(n_quantiles=min(1000, len(i_tr)), output_distribution="normal", random_state=seed)
            X_tr_cont = qt_s.fit_transform(Xc_s[i_tr])
            X_cal_cont = qt_s.transform(Xc_s[i_cal])
            X_val_cont = qt_s.transform(Xc_s[i_val])

            if protocol == "U":
                qt_t = QuantileTransformer(n_quantiles=min(1000, len(i_t_adapt)), output_distribution="normal", random_state=seed)
                qt_t.fit(Xc_t[i_t_adapt])
                X_t_adapt_cont = qt_t.transform(Xc_t[i_t_adapt])
                X_t_eval_cont = qt_t.transform(Xc_t[i_t_eval])
                X_tr_aligned, mu_t, A = _coral_align(X_tr_cont, X_t_adapt_cont)
                mu_s = np.mean(X_tr_cont, axis=0, keepdims=True)
                X_cal_aligned = (X_cal_cont - mu_s) @ A + mu_t
                X_val_aligned = (X_val_cont - mu_s) @ A + mu_t
                X_tr_f = np.hstack([X_tr_aligned, Xk_s[i_tr]])
                X_cal_f = np.hstack([X_cal_aligned, Xk_s[i_cal]])
                X_val_f = np.hstack([X_val_aligned, Xk_s[i_val]])
                X_te_adapt_f = np.hstack([X_t_adapt_cont, Xk_t[i_t_adapt]])
                X_te_eval_f = np.hstack([X_t_eval_cont, Xk_t[i_t_eval]])
                y_te_eval = y_t[i_t_eval]
            else:
                X_tr_f = np.hstack([X_tr_cont, Xk_s[i_tr]])
                X_cal_f = np.hstack([X_cal_cont, Xk_s[i_cal]])
                X_val_f = np.hstack([X_val_cont, Xk_s[i_val]])
                X_te_eval_f = np.hstack([qt_s.transform(Xc_t[i_t_eval]), Xk_t[i_t_eval]])
                y_te_eval = y_t[i_t_eval]

            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=8, class_weight="balanced", random_state=seed)
            clf.fit(X_tr_f, y_s[i_tr])

            # Platt calibration on s_cal
            p_cal_raw = clf.predict_proba(X_cal_f)[:, 1].reshape(-1, 1)
            platt = LogisticRegression(C=1.0, max_iter=200)
            platt.fit(p_cal_raw, y_s[i_cal])

            p_val = platt.predict_proba(clf.predict_proba(X_val_f)[:, 1].reshape(-1, 1))[:, 1]
            p_te_raw = platt.predict_proba(clf.predict_proba(X_te_eval_f)[:, 1].reshape(-1, 1))[:, 1]

            pi_t_est = float("nan")
            if protocol == "U":
                p_ad = platt.predict_proba(clf.predict_proba(X_te_adapt_f)[:, 1].reshape(-1, 1))[:, 1]
                _, pi_t_est, _ = _em_prior_adjust(p_ad, float(y_s[i_cal].mean()))
                pi_s = float(np.clip(y_s[i_cal].mean(), 1e-4, 1.0 - 1e-4))
                num = (pi_t_est / pi_s) * np.clip(p_te_raw, 1e-6, 1.0 - 1e-6)
                den = num + ((1.0 - pi_t_est) / (1.0 - pi_s)) * (1.0 - np.clip(p_te_raw, 1e-6, 1.0 - 1e-6))
                p_te = np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)
            else:
                p_te = p_te_raw

            ben_val = p_val[y_s[i_val] == 0]
            for fpr_cap in (0.05, 0.10):
                thr = float(np.quantile(ben_val, 1.0 - fpr_cap)) if len(ben_val) > 0 else 0.5
                pred = (p_te >= thr).astype(int)
                bal = float(balanced_accuracy_score(y_te_eval, pred))
                rec = float(recall_score(y_te_eval, pred, zero_division=0))
                fpr = float(((pred == 1) & (y_te_eval == 0)).sum() / max(1, (y_te_eval == 0).sum()))
                mf1 = float(f1_score(y_te_eval, pred, average="macro", zero_division=0))
                auc = float(roc_auc_score(y_te_eval, p_te))
                passed = (bal >= 0.65) and (rec >= 0.65) and (fpr <= 0.20)
                rows.append(
                    {
                        "protocol": protocol,
                        "experiment": exp,
                        "source": src,
                        "target": tgt,
                        "seed": seed,
                        "source_fpr_cap": fpr_cap,
                        "threshold": thr,
                        "est_target_prior": pi_t_est,
                        "balanced_accuracy": bal,
                        "attack_recall": rec,
                        "fpr": fpr,
                        "macro_f1": mf1,
                        "roc_auc": auc,
                        "gate_pass": passed,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gap 1 Protocol S and U.")
    parser.add_argument("--protocol", choices=["S", "U", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    protos = ["S", "U"] if args.protocol == "both" else [args.protocol]
    for proto in protos:
        t0 = time.perf_counter()
        df = run_protocol(proto, args.seeds)
        out_csv = OUT / f"protocol_{proto}_results.csv"
        df.to_csv(out_csv, index=False)
        passes = int(df["gate_pass"].sum())
        print(f"=== Protocol {proto} ({time.perf_counter()-t0:.1f}s): gate_passes={passes}/{len(df)} ===")
        print(df.groupby(["experiment", "source_fpr_cap"])[["balanced_accuracy", "attack_recall", "fpr", "roc_auc", "gate_pass"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
