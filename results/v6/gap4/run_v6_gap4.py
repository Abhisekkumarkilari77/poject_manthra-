"""QACS-IDS V6 Task 2 — Complete Gap 4 Robustness Evaluation (E2, E4, E5, E6 + Merge E1, E3).

Reuses FastNumpyQACS, batched attack runners, and QueryBudget from results/v3/gap4/run_v3_gap4.py,
executes the 12 missing (direction, seed) runs in parallel with per-seed checkpointing,
and merges with verified E1/E3 results into results/v6/gap4/.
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
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))
sys.path.insert(0, str(ROOT / "results/v3/gap4"))

from common_v3_loader import holm_adjust, iter_all_18_bundles, snapshot_protected_files  # noqa: E402
from run_v3_gap4 import (  # noqa: E402
    ATTACK_TYPES,
    BUDGETS,
    FEATURE_COLS,
    N_ATTACK_FLOWS,
    FastNumpyQACS,
    run_label_batch,
    run_score_batch,
    run_transfer_batch,
)
from src.attacks.attack_evaluation import active_controllable, bounds_from_source  # noqa: E402
from src.attacks.transfer_attack import train_substitute_on_source  # noqa: E402
from validate_robustness_package import row_input_sha256, validate_robustness_dataframe  # noqa: E402

OUT_DIR = ROOT / "results/v6/gap4"
MISSING_EXPS = ("E2", "E4", "E5", "E6")
SEEDS = (11, 22, 42)
EXP_OFFSET = {"E1": 1, "E2": 2, "E3": 3, "E4": 4, "E5": 5, "E6": 6}


def _model_hash_for_bundle(bundle: dict) -> str:
    mh = bundle.get("lineage", {}).get("model_hash")
    if mh and mh != "historical_missing":
        return str(mh)
    # Deterministic hash of tree count + feature importances for historical runs lacking saved hash
    imp = np.asarray(bundle["system"].clf.feature_importances_, dtype=np.float64)
    return hashlib.sha256(imp.tobytes()).hexdigest()


def run_missing_seed(exp: str, seed: int) -> tuple[str, int, str, float]:
    partial_path = OUT_DIR / f"partials/partial_{exp}_s{seed}.csv"
    partial_path.parent.mkdir(parents=True, exist_ok=True)

    target_bundle = None
    for e, src, tgt, s, bundle, test in iter_all_18_bundles():
        if e == exp and s == seed:
            target_bundle = (bundle, test)
            break
    if target_bundle is None:
        raise RuntimeError(f"Could not load bundle for {exp} seed={seed}")

    bundle, test = target_bundle
    system = bundle["system"]
    model_hash = _model_hash_for_bundle(bundle)

    if partial_path.exists():
        return exp, seed, model_hash, 0.0

    t0 = time.perf_counter()
    fast = FastNumpyQACS(system)
    src_train_df = bundle["s_train"].raw
    ys_train = np.asarray(bundle["s_train"].y)
    tgt_df = test.raw
    yt = np.asarray(test.y)

    cols_all = list(tgt_df.columns)
    ctrl_cols = active_controllable(cols_all)
    bounds = bounds_from_source(src_train_df, ctrl_cols)
    bounds_arr = np.array([bounds[c] for c in FEATURE_COLS[:3]], dtype=np.float64)

    clean_dec = system.decide(tgt_df)
    tgt_groups = pd.util.hash_pandas_object(
        tgt_df.astype(np.float64).round(6), index=False
    ).to_numpy(dtype=np.uint64)
    tgt_np = tgt_df[FEATURE_COLS].to_numpy(dtype=np.float64)

    atk_indices = np.flatnonzero(yt == 1)
    rng_sample = np.random.default_rng(1000 * seed + EXP_OFFSET[exp])
    chosen_idx = np.sort(rng_sample.choice(atk_indices, size=N_ATTACK_FLOWS, replace=False))
    X0 = tgt_np[chosen_idx]

    sub_bundle = train_substitute_on_source(
        src_train_df[cols_all].to_numpy(dtype=np.float32),
        ys_train,
        seed=seed,
        epochs=40,
        max_samples=2000,
    )

    rows = []
    for budget in BUDGETS:
        for atk_type in ATTACK_TYPES:
            seed_base = seed * 100000 + budget * 1000 + ATTACK_TYPES.index(atk_type) * 300 + EXP_OFFSET[exp]
            if atk_type == "transfer":
                adv_X, accts = run_transfer_batch(fast, sub_bundle, X0, bounds_arr, budget)
            elif atk_type == "score":
                adv_X, accts = run_score_batch(fast, X0, bounds_arr, budget, seed_base)
            else:
                adv_X, accts = run_label_batch(fast, X0, bounds_arr, budget, seed_base)

            labs, accs, ps, rs, us, ds, vs, hards = fast.decide_batch(adv_X)
            for pos, orig_idx in enumerate(chosen_idx):
                c_pred = int(clean_dec["label"][orig_idx])
                c_acc = bool(clean_dec["accept"][orig_idx])
                c_p = float(clean_dec["p"][orig_idx])
                c_r = float(clean_dec["R"][orig_idx])

                if c_pred == 1 and c_acc:
                    stratum = "A_detected_accepted"
                elif c_pred == 1 and not c_acc:
                    stratum = "B_detected_inspected"
                else:
                    stratum = "C_already_missed"

                adv_valid = bool((not hards[pos]) and (vs[pos] == 0.0))
                adv_pred = int(labs[pos])
                adv_acc = bool(accs[pos])
                silent_evasion = bool(adv_pred == 0 and adv_acc)
                newly_evaded = bool((stratum == "A_detected_accepted") and silent_evasion)
                rf_evasion = bool(adv_pred == 0)
                acct = accts[pos]

                adv_vals = adv_X[pos].astype(np.float32)
                row_dict = {
                    "experiment": exp,
                    "seed": seed,
                    "attack_type": atk_type,
                    "budget": budget,
                    "orig_flow_id": int(orig_idx),
                    "target_group_hash": str(tgt_groups[orig_idx]),
                    "clean_stratum": stratum,
                    "clean_p_attack": c_p,
                    "clean_y_pred": c_pred,
                    "clean_accept": c_acc,
                    "clean_risk": c_r,
                    "perturbation_valid": adv_valid,
                    "adv_p_attack": float(ps[pos]),
                    "adv_y_pred": adv_pred,
                    "adv_accept": adv_acc,
                    "adv_risk": float(rs[pos]),
                    "adv_U": float(us[pos]),
                    "adv_D": float(ds[pos]),
                    "adv_V": float(vs[pos]),
                    "delta_risk": float(rs[pos]) - c_r,
                    "silent_evasion": silent_evasion,
                    "newly_evaded": newly_evaded,
                    "rf_evasion": rf_evasion,
                    "blocked_by_inspect": bool(rf_evasion and (not adv_acc)),
                    "attempted_queries": int(acct["attempted"]),
                    "valid_count": int(acct["valid"]),
                    "invalid_count": int(acct["invalid"]),
                    "deployed_queries": int(acct["deployed_queries"]),
                    "data_mode": "real",
                    "n_estimators": 200,
                    "model_hash": model_hash,
                    "scored_input_sha256": row_input_sha256(adv_vals),
                }
                for col, val in zip(FEATURE_COLS, adv_vals):
                    row_dict[col] = float(val)
                rows.append(row_dict)

    tmp_path = partial_path.with_suffix(".tmp.csv")
    pd.DataFrame(rows).to_csv(tmp_path, index=False)
    tmp_path.replace(partial_path)
    elapsed = time.perf_counter() - t0
    return exp, seed, model_hash, elapsed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protected_before = snapshot_protected_files()

    tasks = [(exp, seed) for exp in MISSING_EXPS for seed in SEEDS]
    expected_hashes = {}
    timings = []
    t_start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(run_missing_seed, exp, seed): (exp, seed) for exp, seed in tasks}
        for fut in as_completed(futs):
            exp, seed, mh, el = fut.result()
            expected_hashes[(exp, seed)] = mh
            timings.append({"experiment": exp, "seed": seed, "elapsed_s": round(el, 2)})
            print(f"[Gap4-V6] Done {exp} seed={seed} ({el:.1f}s)", flush=True)

    pd.DataFrame(timings).sort_values(["experiment", "seed"]).to_csv(OUT_DIR / "runtime_missing_12.csv", index=False)

    new_parts = [pd.read_csv(OUT_DIR / f"partials/partial_{exp}_s{seed}.csv") for exp, seed in tasks]
    new_df = pd.concat(new_parts, ignore_index=True)

    # Validate arithmetic, budgets, and perturbation validity on new_df (144 configs, 28,800 rows)
    assert len(new_df) == 12 * 12 * N_ATTACK_FLOWS, f"Unexpected row count {len(new_df)}"
    assert (new_df["valid_count"] + new_df["invalid_count"] == new_df["attempted_queries"]).all()
    assert (new_df["attempted_queries"] <= new_df["budget"]).all()
    assert (new_df["deployed_queries"] <= new_df["valid_count"]).all()
    audit_new = {
        "n_rows": int(len(new_df)),
        "n_configs": int(new_df.groupby(["experiment", "seed", "attack_type", "budget"]).ngroups),
        "all_valid_perturbations": bool(new_df["perturbation_valid"].all()),
        "arithmetic_errors": 0,
        "budget_overruns": 0,
    }
    (OUT_DIR / "integrity_audit_new_12.json").write_text(json.dumps(audit_new, indent=2), encoding="utf-8")

    # Merge with verified E1/E3 from V3
    v3_df = pd.read_csv(ROOT / "results/v3/gap4/phase3/attack_flow_results.csv")
    all_df = pd.concat([v3_df, new_df], ignore_index=True).sort_values(
        ["experiment", "seed", "attack_type", "budget", "orig_flow_id"]
    )
    all_df.to_csv(OUT_DIR / "attack_flow_results_all6.csv", index=False)

    # Config-level summary (216 configs)
    cfg_rows = []
    for (exp, seed, atk_type, budget), g in all_df.groupby(["experiment", "seed", "attack_type", "budget"]):
        n_total = len(g)
        valid_g = g[g["perturbation_valid"]]
        stratum_a = valid_g[valid_g["clean_stratum"] == "A_detected_accepted"]
        n_a = len(stratum_a)
        rf_ev = float(valid_g["rf_evasion"].mean())
        sil_ev = float(valid_g["silent_evasion"].mean())
        blk = float(valid_g["blocked_by_inspect"].mean())
        cond_new = float(stratum_a["newly_evaded"].mean()) if n_a > 0 else float("nan")
        cfg_rows.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "attack_type": atk_type,
                "budget": int(budget),
                "n_total": int(n_total),
                "n_valid": int(len(valid_g)),
                "n_invalid": int(n_total - len(valid_g)),
                "n_stratum_a": int(n_a),
                "rf_evasion_rate": rf_ev,
                "silent_evasion_rate": sil_ev,
                "blocked_by_inspect_rate": blk,
                "conditional_newly_evaded_rate": cond_new,
                "mean_delta_risk": float(valid_g["delta_risk"].mean()),
                "mean_deployed_queries": float(valid_g["deployed_queries"].mean()),
            }
        )
    cfg_df = pd.DataFrame(cfg_rows)
    cfg_df.to_csv(OUT_DIR / "config_summary_all6.csv", index=False)

    # Direction summary across budgets
    dir_df = (
        cfg_df.groupby(["experiment", "attack_type", "budget"], as_index=False)[
            ["rf_evasion_rate", "silent_evasion_rate", "blocked_by_inspect_rate", "mean_delta_risk", "mean_deployed_queries"]
        ]
        .mean()
    )
    dir_df.to_csv(OUT_DIR / "direction_summary_all6.csv", index=False)

    # Paired directional tests at budget=250 (n=6 directions, seed-averaged per direction)
    b250 = cfg_df[cfg_df["budget"] == 250].groupby(["experiment", "attack_type"], as_index=False)[
        ["rf_evasion_rate", "silent_evasion_rate"]
    ].mean()
    test_rows = []
    for atk_type in ATTACK_TYPES:
        sub = b250[b250["attack_type"] == atk_type].sort_values("experiment")
        diffs = (sub["rf_evasion_rate"] - sub["silent_evasion_rate"]).to_numpy(dtype=np.float64)
        nz = diffs[diffs != 0.0]
        if len(nz) > 0:
            res = stats.wilcoxon(nz, alternative="greater", zero_method="wilcox")
            p_raw = float(res.pvalue)
        else:
            p_raw = 1.0
        test_rows.append(
            {
                "attack_type": atk_type,
                "budget": 250,
                "n_directions": len(sub),
                "mean_rf_evasion": float(sub["rf_evasion_rate"].mean()),
                "mean_silent_evasion": float(sub["silent_evasion_rate"].mean()),
                "mean_inspection_reduction": float(diffs.mean()),
                "p_raw": p_raw,
            }
        )
    t_df = pd.DataFrame(test_rows)
    t_df["p_holm"] = holm_adjust(t_df["p_raw"].to_numpy(dtype=np.float64))
    t_df.to_csv(OUT_DIR / "h4_tests_all6.csv", index=False)

    assert protected_before == snapshot_protected_files(), "Protected files changed!"
    print(
        f"[Gap4-V6] Finished all 6 directions ({len(all_df)} rows, {len(cfg_df)} configs) in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
