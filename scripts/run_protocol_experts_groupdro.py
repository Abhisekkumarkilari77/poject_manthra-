"""Run Phases 5-7: Protocol Experts + GroupDRO on F_COMMON_V3C across 18 runs."""

from __future__ import annotations

import json
import sys
import time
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

from scripts.fix_gap1_advanced import _load_v3c
from src.models.group_dro import GroupDROProtocolExperts
from src.models.protocol_experts import ProtocolExpertClassifier

OUT = ROOT / "results" / "uniform_resolution" / "protocol_s"


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {ds: _load_v3c(ds, max_rows=30000) for ds in ("cic", "unsw", "ton")}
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
        Xc_s, Xk_s, y_s = data[src]
        Xc_t, Xk_t, y_t = data[tgt]
        p_s_id = np.argmax(Xk_s, axis=1)
        p_t_id = np.argmax(Xk_t, axis=1)

        for seed in (11, 22, 42):
            idx = np.arange(len(y_s))
            i_tr, i_tmp = train_test_split(idx, test_size=0.40, stratify=y_s, random_state=seed)
            i_cal, i_val = train_test_split(i_tmp, test_size=0.50, stratify=y_s[i_tmp], random_state=seed)

            qt = QuantileTransformer(n_quantiles=min(1000, len(i_tr)), output_distribution="normal", random_state=seed)
            X_tr = np.hstack([qt.fit_transform(Xc_s[i_tr]), Xk_s[i_tr]])
            X_cal = np.hstack([qt.transform(Xc_s[i_cal]), Xk_s[i_cal]])
            X_val = np.hstack([qt.transform(Xc_s[i_val]), Xk_s[i_val]])
            X_te = np.hstack([qt.transform(Xc_t), Xk_t])

            # Subgroups for GroupDRO: protocol x log-duration quartile
            dur_q = np.digitize(Xc_s[i_tr, 0], np.quantile(Xc_s[i_tr, 0], [0.25, 0.5, 0.75]))
            groups = p_s_id[i_tr] * 4 + dur_q

            models = {
                "Global_HistGB": HistGradientBoostingClassifier(max_iter=120, max_depth=8, early_stopping=True, class_weight="balanced", random_state=seed).fit(X_tr, y_s[i_tr]),
                "Protocol_Experts": ProtocolExpertClassifier(random_state=seed).fit(X_tr, y_s[i_tr], p_s_id[i_tr]),
                "GroupDRO_Experts": GroupDROProtocolExperts(eta=0.05, rounds=4, random_state=seed).fit(X_tr, y_s[i_tr], p_s_id[i_tr], groups),
            }

            for mname, mobj in models.items():
                if mname == "Global_HistGB":
                    pc_raw = mobj.predict_proba(X_cal)[:, 1]
                    pv_raw = mobj.predict_proba(X_val)[:, 1]
                    pt_raw = mobj.predict_proba(X_te)[:, 1]
                else:
                    pc_raw = mobj.predict_proba(X_cal, p_s_id[i_cal])[:, 1]
                    pv_raw = mobj.predict_proba(X_val, p_s_id[i_val])[:, 1]
                    pt_raw = mobj.predict_proba(X_te, p_t_id)[:, 1]

                platt = LogisticRegression(C=1.0, max_iter=200).fit(pc_raw.reshape(-1, 1), y_s[i_cal])
                p_val = platt.predict_proba(pv_raw.reshape(-1, 1))[:, 1]
                p_te = platt.predict_proba(pt_raw.reshape(-1, 1))[:, 1]
                ben_val = p_val[y_s[i_val] == 0]

                for cap in (0.05, 0.10):
                    thr = float(np.quantile(ben_val, 1.0 - cap)) if len(ben_val) > 0 else 0.5
                    pred = (p_te >= thr).astype(int)
                    bal = float(balanced_accuracy_score(y_t, pred))
                    rec = float(recall_score(y_t, pred, zero_division=0))
                    fpr = float(((pred == 1) & (y_t == 0)).sum() / max(1, (y_t == 0).sum()))
                    mf1 = float(f1_score(y_t, pred, average="macro", zero_division=0))
                    auc = float(roc_auc_score(y_t, p_te))
                    rows.append(
                        {
                            "model": mname,
                            "experiment": exp,
                            "seed": seed,
                            "source_fpr_cap": cap,
                            "balanced_accuracy": bal,
                            "attack_recall": rec,
                            "fpr": fpr,
                            "macro_f1": mf1,
                            "roc_auc": auc,
                            "gate_pass": (bal >= 0.65) and (rec >= 0.65) and (fpr <= 0.20),
                        }
                    )
        print(f"[phases5-7] {exp}: done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "protocol_experts_groupdro_results.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({"rows": len(df), "elapsed_s": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print(df.groupby(["model", "source_fpr_cap"])[["balanced_accuracy", "attack_recall", "fpr", "roc_auc", "gate_pass"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
