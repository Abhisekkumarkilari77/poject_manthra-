"""Boundary 1a: Run inventory across all 18 frozen 200-tree runs (E1-E6 x seeds 11, 22, 42)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from results.v3.common_v3_loader import (  # noqa: E402
    FEATURES_6,
    iter_all_18_bundles,
    sha256_file,
)
from src.evaluation.cohort_evidence import sample_digest  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def build_inventory(bundles=None) -> pd.DataFrame:
    recovery = json.loads((ROOT / "results/v3/gap1/recovery.json").read_text(encoding="utf-8"))
    ton_mapping_sha = sha256_file(ROOT / "results/v3/gap1/feature_mapping_v3.yaml")
    rows = []

    iterator = bundles if bundles is not None else iter_all_18_bundles()
    for exp, src, tgt, seed, bundle, test in iterator:
        system = bundle["system"]
        lineage = bundle.get("lineage", {})
        policy_json = json.dumps({
            "weights": [float(w) for w in system.cfg.weights],
            "tau": float(system.cfg.tau),
            "tau_e": float(system.cfg.tau_e),
            "threshold": float(system.cfg.threshold),
        }, sort_keys=True)
        policy_hash = hashlib.sha256(policy_json.encode("utf-8")).hexdigest()
        tgt_digest = sample_digest(test.raw, np.asarray(test.y))
        src_digest = sample_digest(bundle["s_train"].raw, np.asarray(bundle["s_train"].y))

        # Split disjointness check
        s_train_g = set(pd.util.hash_pandas_object(bundle["s_train"].raw.astype("float64").round(6), index=False))
        s_val_g = set(pd.util.hash_pandas_object(bundle["s_val"].raw.astype("float64").round(6), index=False))
        s_fval_g = set(pd.util.hash_pandas_object(bundle["s_fval"].raw.astype("float64").round(6), index=False))
        split_disjoint = (len(s_train_g & s_val_g) == 0) and (len(s_train_g & s_fval_g) == 0) and (len(s_val_g & s_fval_g) == 0)

        rows.append({
            "experiment": exp,
            "source": src,
            "target": tgt,
            "seed": int(seed),
            "source_train_rows": int(len(bundle["s_train"].y)),
            "target_rows": int(len(test.y)),
            "source_train_digest": src_digest,
            "target_cohort_digest": tgt_digest,
            "feature_order": ",".join(list(test.raw.columns)),
            "n_estimators": int(len(system.clf.estimators_)),
            "model_hash": lineage.get("model_hash", "historical_missing" if exp in ("E2", "E4", "E5", "E6") else ""),
            "policy_hash": policy_hash,
            "split_group_disjoint": bool(split_disjoint),
            "ton_mapping_sha256": ton_mapping_sha if "ton" in (src, tgt) else "not_applicable",
            "ton_recovery_members": int(len(recovery.get("members", recovery.get("selected_members", [])))) if "ton" in (src, tgt) else 0,
        })

    df = pd.DataFrame(rows).sort_values(["experiment", "seed"]).reset_index(drop=True)
    df.to_csv(OUT_DIR / "run_inventory.csv", index=False)
    return df


if __name__ == "__main__":
    df = build_inventory()
    print("Saved run_inventory.csv:", len(df), "rows")
