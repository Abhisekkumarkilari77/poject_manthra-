"""Boundary 2: Cohort provenance registry & grouped sensitivity (row ID vs 6-feature group)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from results.v3.common_v3_loader import FEATURES_6, iter_all_18_bundles  # noqa: E402
from src.evaluation.cohort_evidence import sample_digest  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent


def build_cohorts_and_sensitivity(bundles=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    seen_targets: dict[str, dict] = {}
    cic_samples: dict[str, pd.DataFrame] = {}

    iterator = bundles if bundles is not None else iter_all_18_bundles()
    for exp, src, tgt, seed, bundle, test in iterator:
        x, y = test.raw, np.asarray(test.y)
        dig = sample_digest(x, y)
        if dig not in seen_targets:
            seen_targets[dig] = {
                "target_cohort_digest": dig,
                "dataset": tgt,
                "archive": {
                    "cic": "Data_sets/CIC-IDS2017.zip",
                    "unsw": "Data_sets/UNSW-NB15.zip",
                    "ton": "Data_sets/ToN-IoT-Processed-Network.zip",
                }[tgt],
                "site_id": f"{tgt}_benchmark_release",
                "capture_period": {
                    "cic": "Mon-Fri 5-day capture (8 CSVs)",
                    "unsw": "2015-01-22 & 2015-02-17 sessions",
                    "ton": "Processed_Network_dataset (23 CSVs)",
                }[tgt],
                "sensor_provenance": {"cic": "CICFlowMeter", "unsw": "Argus/Bro", "ton": "Zeek"}[tgt],
                "target_rows": int(len(y)),
                "distinct_6feat_groups": int(len(x.astype("float64").round(6).drop_duplicates())),
                "directions_using_cohort": [exp],
                "independent_external_capture": False,
                "independent_cohorts_n": 1,
            }
        else:
            if exp not in seen_targets[dig]["directions_using_cohort"]:
                seen_targets[dig]["directions_using_cohort"].append(exp)

        if tgt == "cic" and seed == 11:
            cic_samples[exp] = x.astype("float64").round(6).drop_duplicates()

    shared_cic = len(cic_samples["E3"].merge(cic_samples["E5"], on=FEATURES_6)) if {"E3", "E5"} <= set(cic_samples) else 0

    reg_rows = []
    for dig, info in seen_targets.items():
        info_copy = dict(info)
        info_copy["directions_using_cohort"] = ",".join(sorted(info_copy["directions_using_cohort"]))
        info_copy["shared_cic_6feat_groups_E3_E5"] = shared_cic if info_copy["dataset"] == "cic" else 0
        reg_rows.append(info_copy)

    reg_df = pd.DataFrame(reg_rows)
    reg_df.to_csv(OUT_DIR / "cohort_registry.csv", index=False)

    # Grouped sensitivity on Gap 4 (row ID vs 6-feature group)
    h4 = pd.read_csv(ROOT / "results/v3/gap4/phase3/attack_flow_results.csv")
    sens_rows = []
    for exp in ("E1", "E3"):
        sub = h4[h4["experiment"] == exp]
        n_ids = int(sub["orig_flow_id"].nunique())
        n_groups = int(sub["target_group_hash"].nunique())
        for atk_type in ("transfer", "score", "label"):
            s_q250 = sub[(sub["attack_type"] == atk_type) & (sub["budget"] == 250)]
            by_id = s_q250.groupby("orig_flow_id")["silent_evasion"].mean()
            by_grp = s_q250.groupby("target_group_hash")["silent_evasion"].mean()
            sens_rows.append({
                "experiment": exp,
                "attack_type": atk_type,
                "budget": 250,
                "unique_orig_flow_ids": n_ids,
                "unique_6feat_groups": n_groups,
                "mean_evasion_by_flow_id": float(by_id.mean()),
                "mean_evasion_by_6feat_group": float(by_grp.mean()),
                "independent_cohorts_n": 1,
            })

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUT_DIR / "grouped_sensitivity.csv", index=False)
    return reg_df, sens_df


if __name__ == "__main__":
    reg_df, sens_df = build_cohorts_and_sensitivity()
    print("Saved cohort_registry.csv:", len(reg_df), "cohorts")
    print("Saved grouped_sensitivity.csv:", len(sens_df), "rows")
