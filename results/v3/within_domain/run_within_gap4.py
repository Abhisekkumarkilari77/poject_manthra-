"""Same-Domain (Within-Domain) Gap 4: Query-Limited Black-Box Robustness (108 configs / 21,600 rows)."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
V3 = ROOT / "results" / "v3"
OUT = V3 / "within_domain"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V3 / "gap4"))

from extension_audit import FEATURE_COLS, SEEDS, require, sha, write, load
from run_v3_gap4 import (
    FastNumpyQACS,
    run_transfer_batch,
    run_score_batch,
    run_label_batch,
    train_substitute_on_source,
    bounds_from_source,
    active_controllable,
    BUDGETS,
    ATTACK_TYPES,
    N_ATTACK_FLOWS,
)
from run_within_preflight_and_g1_to_g3 import DATASETS, holm_adjust, load_system_and_splits
from validate_robustness_package import row_input_sha256, validate_robustness_dataframe


def run_single_within_seed(wname: str, seed: int) -> str:
    partial_path = OUT / f"tables/partial_{wname}_s{seed}.csv"
    if partial_path.exists():
        print(f"Skipping {wname} s{seed} (cached)", flush=True)
        return str(partial_path)

    t0 = time.perf_counter()
    src_n, tgt_n, exp_src = DATASETS[wname]
    inv = pd.read_csv(ROOT / "results/v4/reassessment/tables/run_inventory.csv")
    inv_row = inv[(inv.experiment == exp_src) & (inv.seed == seed)].iloc[0]
    model_hash = str(inv_row["model_sha256"])

    sys_obj, train, _, _, X_test, y_test = load_system_and_splits(
        ROOT / inv_row["model_path"], src_n, tgt_n, seed
    )
    # Ensure FastNumpyQACS sees .pre.inner if pre is already a ColumnTransformer
    if not hasattr(sys_obj.pre, "inner"):
        sys_obj.pre = SimpleNamespace(inner=sys_obj.pre)

    fast = FastNumpyQACS(sys_obj)
    src_train_df = train.raw[FEATURE_COLS]
    ys_train = np.asarray(train.y, dtype=int)
    tgt_np = X_test[FEATURE_COLS].to_numpy(dtype=np.float64)

    ctrl_cols = active_controllable(FEATURE_COLS)
    bounds = bounds_from_source(src_train_df, ctrl_cols)
    bounds_arr = np.array([bounds[c] for c in FEATURE_COLS[:3]], dtype=np.float64)

    clean_lab, clean_acc, clean_p, clean_r, clean_u, clean_d, clean_v, _ = fast.decide_batch(tgt_np)
    tgt_groups = pd.util.hash_pandas_object(
        X_test[FEATURE_COLS].astype(np.float64).round(6), index=False
    ).to_numpy(dtype=np.uint64)

    atk_indices = np.flatnonzero(y_test == 1)
    rng_sample = np.random.default_rng(1000 * seed + (1 if wname == "WITHIN_CIC" else (3 if wname == "WITHIN_UNSW" else 5)))
    chosen_idx = np.sort(rng_sample.choice(atk_indices, size=N_ATTACK_FLOWS, replace=False))
    X0 = tgt_np[chosen_idx]

    sub_bundle = train_substitute_on_source(
        src_train_df.to_numpy(dtype=np.float32),
        ys_train,
        seed=seed,
        epochs=40,
        max_samples=2000,
    )

    rows = []
    for budget in BUDGETS:
        for atk_type in ATTACK_TYPES:
            if atk_type == "transfer":
                adv_X, accts = run_transfer_batch(fast, sub_bundle, X0, bounds_arr, budget)
            elif atk_type == "score":
                adv_X, accts = run_score_batch(fast, X0, bounds_arr, budget, seed_base=seed * 10000 + budget)
            else:
                adv_X, accts = run_label_batch(fast, X0, bounds_arr, budget, seed_base=seed * 20000 + budget)

            adv_lab, adv_acc, adv_p, adv_r, adv_u, adv_d, adv_v, adv_hard = fast.decide_batch(adv_X)
            for k in range(N_ATTACK_FLOWS):
                orig_idx = int(chosen_idx[k])
                qb = accts[k]
                c_lab = int(clean_lab[orig_idx])
                c_acc = bool(clean_acc[orig_idx])
                c_p = float(clean_p[orig_idx])
                c_r = float(clean_r[orig_idx])
                if c_lab == 1 and c_acc:
                    stratum = "A_detected_accepted"
                elif c_lab == 1 and not c_acc:
                    stratum = "B_detected_inspected"
                else:
                    stratum = "C_already_missed"

                adv_pred = int(adv_lab[k])
                a_acc = bool(adv_acc[k])
                rf_ev = bool(adv_pred == 0)
                sil_ev = bool(rf_ev and a_acc)
                p_valid = bool((not adv_hard[k]) and adv_v[k] == 0.0)
                adv_vals = adv_X[k].astype(np.float32)
                rows.append({
                    "experiment": wname,
                    "seed": int(seed),
                    "attack_type": atk_type,
                    "budget": int(budget),
                    "orig_flow_id": orig_idx,
                    "target_group_hash": str(tgt_groups[orig_idx]),
                    "clean_stratum": stratum,
                    "clean_p_attack": c_p,
                    "clean_y_pred": c_lab,
                    "clean_accept": c_acc,
                    "clean_risk": c_r,
                    "perturbation_valid": p_valid,
                    "adv_p_attack": float(adv_p[k]),
                    "adv_y_pred": adv_pred,
                    "adv_accept": a_acc,
                    "adv_risk": float(adv_r[k]),
                    "adv_U": float(adv_u[k]),
                    "adv_D": float(adv_d[k]),
                    "adv_V": float(adv_v[k]),
                    "delta_risk": float(adv_r[k]) - c_r,
                    "silent_evasion": sil_ev,
                    "newly_evaded": bool((stratum == "A_detected_accepted") and sil_ev),
                    "rf_evasion": rf_ev,
                    "blocked_by_inspect": bool(rf_ev and (not a_acc)),
                    "attempted_queries": int(qb["attempted"]),
                    "valid_count": int(qb["valid"]),
                    "invalid_count": int(qb["invalid"]),
                    "deployed_queries": int(qb["deployed_queries"]),
                    "data_mode": "real",
                    "n_estimators": 200,
                    "model_hash": model_hash,
                    "scored_input_sha256": row_input_sha256(adv_vals),
                    **{f: float(val) for f, val in zip(FEATURE_COLS, adv_vals)},
                })

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(partial_path, index=False)
    print(f"Finished {wname} s{seed} in {time.perf_counter() - t0:.1f}s", flush=True)
    return str(partial_path)


def main():
    jobs = list(product(DATASETS.keys(), SEEDS))
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(run_single_within_seed, w, s) for w, s in jobs]
        for f in as_completed(futs):
            f.result()

    parts = [pd.read_csv(OUT / f"tables/partial_{w}_s{s}.csv", dtype={"target_group_hash": str}) for w, s in jobs]
    df = pd.concat(parts, ignore_index=True)
    require(len(df) == 21600, f"Expected 21600 rows, got {len(df)}")
    df.to_csv(OUT / "tables/within_gap4_attack_flows.csv", index=False)

    inv = pd.read_csv(ROOT / "results/v4/reassessment/tables/run_inventory.csv")
    expected_models = {}
    for wname, (_, _, exp_src) in DATASETS.items():
        for seed in SEEDS:
            expected_models[(wname, seed)] = str(inv[(inv.experiment == exp_src) & (inv.seed == seed)].iloc[0]["model_sha256"])

    audit = validate_robustness_dataframe(df, expected_model_hashes=expected_models)
    audit["total_rows"] = len(df)
    audit["total_configs"] = len(df.groupby(["experiment", "seed", "attack_type", "budget"]))
    write(OUT / "manifests/within_gap4_integrity_audit.json", audit)
    require(audit["passed"], f"Gap 4 audit failed: {audit}")

    # Transition and capture metrics
    m_df = (
        df.groupby(["experiment", "attack_type", "budget"])
        .agg(
            n_flows=("orig_flow_id", "count"),
            rf_evasion_rate=("rf_evasion", "mean"),
            silent_evasion_rate=("silent_evasion", "mean"),
            blocked_by_inspect_rate=("blocked_by_inspect", "mean"),
            mean_deployed_queries=("deployed_queries", "mean"),
        )
        .reset_index()
    )
    m_df.to_csv(OUT / "tables/within_gap4_metrics.csv", index=False)

    # H4 statistical tests per dataset
    stat_rows = []
    for wname in DATASETS:
        sub = df[df.experiment == wname]
        # H4a: score Q=25 vs Q=250
        sc25 = sub[(sub.attack_type == "score") & (sub.budget == 25)].sort_values(["seed", "orig_flow_id"])
        sc250 = sub[(sub.attack_type == "score") & (sub.budget == 250)].sort_values(["seed", "orig_flow_id"])
        diff_a = sc250["silent_evasion"].astype(int).to_numpy() - sc25["silent_evasion"].astype(int).to_numpy()
        p_a = float(stats.wilcoxon(diff_a).pvalue) if np.any(diff_a != 0) else 1.0
        stat_rows.append({"dataset": wname, "hypothesis": "H4a_score_Q25_vs_Q250", "mean_diff": float(diff_a.mean()), "p_raw": p_a})

        # H4b: score vs transfer at Q=250
        tr250 = sub[(sub.attack_type == "transfer") & (sub.budget == 250)].sort_values(["seed", "orig_flow_id"])
        diff_b = sc250["silent_evasion"].astype(int).to_numpy() - tr250["silent_evasion"].astype(int).to_numpy()
        p_b = float(stats.wilcoxon(diff_b).pvalue) if np.any(diff_b != 0) else 1.0
        stat_rows.append({"dataset": wname, "hypothesis": "H4b_score_vs_transfer_Q250", "mean_diff": float(diff_b.mean()), "p_raw": p_b})

        # H4c: QACS blocking (rf_evasion vs silent_evasion) at Q=250 score
        diff_c = sc250["rf_evasion"].astype(int).to_numpy() - sc250["silent_evasion"].astype(int).to_numpy()
        p_c = float(stats.wilcoxon(diff_c).pvalue) if np.any(diff_c != 0) else 1.0
        stat_rows.append({"dataset": wname, "hypothesis": "H4c_inspect_blocking_score_Q250", "mean_diff": float(diff_c.mean()), "p_raw": p_c})

    s_df = pd.DataFrame(stat_rows)
    s_df["p_holm"] = holm_adjust(s_df["p_raw"].to_numpy())
    s_df["significant_0_05"] = s_df["p_holm"] < 0.05
    s_df.to_csv(OUT / "tables/within_gap4_h4_stats.csv", index=False)

    # Plot attack vs budget
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, wname in zip(axes, DATASETS):
        sub = m_df[m_df.experiment == wname]
        for atk in ATTACK_TYPES:
            asub = sub[sub.attack_type == atk]
            ax.plot(asub["budget"], asub["silent_evasion_rate"] * 100, marker="o", label=f"{atk} (Silent)")
        ax.set_title(wname)
        ax.set_xlabel("Query Budget (Q)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Valid Silent Evasion Rate (%)")
    axes[-1].legend(loc="lower right", fontsize=8)
    plt.suptitle("Gap 4 Same-Domain: Valid Silent Evasion vs Query Budget")
    plt.tight_layout()
    plt.savefig(OUT / "figures/within_attack_vs_budget.png", dpi=150)
    plt.close(fig)
    print("Phase 5 complete (Gap 4 same-domain).", flush=True)


if __name__ == "__main__":
    main()
