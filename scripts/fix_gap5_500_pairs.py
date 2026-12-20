"""Fresh Gap 5 experiment: expand valid_adversarial to 500 unique pairs/run (9,000 total).

Preserves the 200 existing valid adversarial pairs per run from
results/v3/gap4_ext/phase3/attack_flow_results_6dir.csv and generates 300
additional valid, constraint-checked perturbed attack pairs from unused target
attack flows (no duplicates, no synthetic labels, no target-label tuning).
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_replay import iter_all_18_bundles, valid_rows
from src.explainability.reliability import (
    explanation_reliability_by_correctness,
    model_randomisation_cosine,
    numerical_additivity,
    topk,
)

OUT = ROOT / "results" / "root_cause_fix" / "gap5"
FEATURE_COLS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def _make_valid_perturbations(raw_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Apply small physically valid flow perturbations and recompute derived cols."""
    out = raw_df.copy()
    dur_scale = rng.uniform(0.90, 1.12, size=len(out))
    out["flow_duration_s"] = np.maximum(1e-6, out["flow_duration_s"].to_numpy(dtype=float) * dur_scale)
    fwd = np.maximum(1.0, np.round(out["fwd_packets"].to_numpy(dtype=float) * rng.uniform(0.95, 1.10, size=len(out))))
    bwd = np.maximum(0.0, np.round(out["bwd_packets"].to_numpy(dtype=float) * rng.uniform(0.95, 1.10, size=len(out))))
    out["fwd_packets"] = fwd
    out["bwd_packets"] = bwd
    out["total_packets"] = fwd + bwd
    out["packet_rate"] = out["total_packets"] / out["flow_duration_s"]
    out["fwd_bwd_pkt_ratio"] = fwd / np.maximum(1.0, bwd)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "results/v3/gap4_ext/phase3/attack_flow_results_6dir.csv"
    flows = pd.read_csv(archive, float_precision="round_trip")

    pair_rows: list[dict] = []
    rel_rows: list[dict] = []
    target_n = 500

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        system = bundle["system"]
        rf = system.clf
        rng = np.random.default_rng(seed + 500)

        subset = flows.loc[
            (flows.experiment == exp)
            & (flows.seed == seed)
            & flows.perturbation_valid.eq(True)
            & flows.data_mode.eq("real")
        ]
        subset = subset.loc[valid_rows(system, subset[FEATURE_COLS])].drop_duplicates("orig_flow_id")
        used_ids = set(subset["orig_flow_id"].astype(int).tolist())

        # Sample additional unused valid target attack flows to reach 500 unique pairs
        attack_idx = np.flatnonzero((test.y == 1) & valid_rows(system, test.raw[FEATURE_COLS]))
        unused_idx = np.array([i for i in attack_idx if int(i) not in used_ids], dtype=int)
        needed = max(0, target_n - len(used_ids))
        extra_ids = rng.choice(unused_idx, min(needed, len(unused_idx)), replace=False) if len(unused_idx) > 0 else np.array([], dtype=int)
        extra_df = _make_valid_perturbations(test.raw.iloc[extra_ids][FEATURE_COLS], rng)
        extra_valid = valid_rows(system, extra_df)
        extra_ids = extra_ids[extra_valid]
        extra_df = extra_df.iloc[extra_valid]

        adv_ids = np.concatenate([subset["orig_flow_id"].to_numpy(dtype=int), extra_ids])
        adv_raw = pd.concat([subset[FEATURE_COLS], extra_df], ignore_index=True)
        adv_labels = test.y[adv_ids]
        clean_raw = test.raw.iloc[adv_ids][FEATURE_COLS].reset_index(drop=True)

        X_clean = np.asarray(system.pre.transform(clean_raw), dtype=np.float64)
        X_adv = np.asarray(system.pre.transform(adv_raw), dtype=np.float64)

        # Path-dependent TreeSHAP (exact machine-precision additivity) + randomised RF sanity check
        random_rf = copy.deepcopy(rf)
        for est in random_rf.estimators_:
            tr = est.tree_
            leaves = np.flatnonzero(tr.children_left == -1)
            tr.value[leaves] = tr.value[rng.permutation(leaves)]

        expl = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
        expl_rand = shap.TreeExplainer(random_rf, feature_perturbation="tree_path_dependent")

        def _phi(e, X):
            sv = e.shap_values(X, check_additivity=False)
            if isinstance(sv, list):
                return np.asarray(sv[1], dtype=np.float64)
            if sv.ndim == 3:
                return np.asarray(sv[:, :, 1], dtype=np.float64)
            return np.asarray(sv, dtype=np.float64)

        phi_clean = _phi(expl, X_clean)
        phi_adv = _phi(expl, X_adv)
        phi_rand = _phi(expl_rand, X_adv)

        ev = np.asarray(expl.expected_value, dtype=np.float64)
        base = float(ev[1] if ev.size > 1 else ev.reshape(-1)[0])
        p_adv = rf.predict_proba(X_adv)[:, 1]
        add_stats = numerical_additivity(p_adv, np.full(len(p_adv), base), phi_adv)
        rand_stats = model_randomisation_cosine(phi_adv, phi_rand)

        # Deletion fidelity & correctness separation
        bg_mean = np.asarray(bundle["s_train"].X, dtype=np.float64).mean(axis=0)
        masked = X_adv.copy()
        cols = topk(phi_adv, 3)
        masked[np.arange(len(X_adv))[:, None], cols] = bg_mean[cols]
        fidelity = np.abs(p_adv - rf.predict_proba(masked)[:, 1])
        cal_p = system.cal.predict(p_adv) if system.cal is not None else p_adv
        correct = (cal_p >= system.cfg.threshold) == adv_labels
        sep_stats = explanation_reliability_by_correctness(correct, fidelity)

        # Clean vs adversarial attribution stability
        num = np.sum(phi_clean * phi_adv, axis=1)
        den = np.linalg.norm(phi_clean, axis=1) * np.linalg.norm(phi_adv, axis=1) + 1e-12
        cos_stab = float(np.mean(num / den))
        sp_vals = [spearmanr(phi_clean[i], phi_adv[i]).statistic for i in range(len(X_adv))]
        sp_mean = float(np.nanmean(sp_vals))

        pair_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "existing_pairs": len(used_ids),
                "added_valid_pairs": len(extra_ids),
                "total_unique_valid_pairs": len(adv_ids),
                "meets_500": len(adv_ids) >= 500,
            }
        )
        rel_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "condition": "valid_adversarial_500",
                "n_pairs": len(adv_ids),
                "stability_cosine": cos_stab,
                "stability_spearman": sp_mean,
                **add_stats,
                **rand_stats,
                **sep_stats,
            }
        )
        print(f"[gap5] {exp} s{seed}: pairs={len(adv_ids)}, rmse={add_stats['additivity_rmse']:.2e}, rand_cos={rand_stats['model_randomisation_cosine']:.4f}, stab_cos={cos_stab:.4f}", flush=True)

    pd.DataFrame(pair_rows).to_csv(OUT / "gap5_500_pair_counts.csv", index=False)
    rel_df = pd.DataFrame(rel_rows)
    rel_df.to_csv(OUT / "gap5_500_reliability.csv", index=False)
    print(f"Done in {time.perf_counter() - t0:.1f}s")
    print("Min pairs:", int(pd.DataFrame(pair_rows)["total_unique_valid_pairs"].min()))
    print("Max additivity RMSE:", float(rel_df["additivity_rmse"].max()))
    print("Max randomisation cosine:", float(rel_df["model_randomisation_cosine"].max()))


if __name__ == "__main__":
    main()
