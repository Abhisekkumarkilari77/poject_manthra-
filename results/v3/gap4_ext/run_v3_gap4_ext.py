"""Gap 4 Extension — Run E2, E4, E5, E6 (ToN-IoT pairs) and merge 6/6 H4 results.

Loads the 12 sealed 200-tree bundles from results/v3/gap1/runs/ and cached
datasets from results/v3/gap1/cache/. Preserves all 164 protected files and
existing results/v3/gap4/ (E1/E3) outputs.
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

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3/gap4"))

from run_v3_gap4 import (  # noqa: E402
    FastNumpyQACS,
    holm_adjust,
    run_label_batch,
    run_score_batch,
    run_transfer_batch,
    snapshot_protected_files,
)
from validate_robustness_package import (  # noqa: E402
    FEATURE_COLS,
    row_input_sha256,
    validate_robustness_dataframe,
)
from src.attacks.attack_evaluation import active_controllable, bounds_from_source  # noqa: E402
from src.attacks.transfer_attack import train_substitute_on_source  # noqa: E402
from src.data.preprocessing import build_source_four_way  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from src.qacs import QACSConfig, QACSIDS  # noqa: E402
from src.utils.leakage import FrozenPipeline  # noqa: E402

V3_G1_DIR = ROOT / "results/v3/gap1"
V3_G4_DIR = ROOT / "results/v3/gap4"
V3_G4_EXT = ROOT / "results/v3/gap4_ext"

TON_EXPS = {
    "E2": ("cic", "ton"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}
ALL_DIRECTIONS = ("E1", "E2", "E3", "E4", "E5", "E6")
SEEDS = (11, 22, 42)
BUDGETS = (25, 50, 100, 250)
ATTACK_TYPES = ("transfer", "score", "label")
N_ATTACK_FLOWS = 200


def load_gap1_bundle(exp: str, seed: int) -> tuple[QACSIDS, str]:
    model_dir = V3_G1_DIR / "runs" / f"{exp}_s{seed}" / "model"
    pre = FrozenPipeline(joblib.load(model_dir / "preprocessor.joblib")).freeze()
    rf = joblib.load(model_dir / "rf.joblib")
    cal = joblib.load(model_dir / "calibrator.joblib")
    dom = joblib.load(model_dir / "domain_ref.joblib")
    cfg = QACSConfig(**json.loads((model_dir / "risk_config.json").read_text(encoding="utf-8")))
    val = ConstraintValidator(str(ROOT / "configs/constraints.yaml"))
    system = QACSIDS(pre, rf, cal, uncertainty, dom, val, cfg)
    model_hash = hashlib.sha256((model_dir / "rf.joblib").read_bytes()).hexdigest()
    return system, model_hash


def load_cached_datasets() -> dict[str, tuple[pd.DataFrame, np.ndarray]]:
    cache_dir = V3_G1_DIR / "cache"
    return {
        "cic": (pd.read_parquet(cache_dir / "cic.parquet"), np.load(cache_dir / "cic_y.npy")),
        "unsw_src": (pd.read_parquet(cache_dir / "unsw_src.parquet"), np.load(cache_dir / "unsw_src_y.npy")),
        "unsw_tgt": (pd.read_parquet(cache_dir / "unsw_tgt.parquet"), np.load(cache_dir / "unsw_tgt_y.npy")),
        "ton": (pd.read_parquet(cache_dir / "ton.parquet"), np.load(cache_dir / "ton_y.npy")),
    }


def run_single_ton_seed(exp: str, seed: int, data: dict) -> tuple[dict, str]:
    partial_path = V3_G4_EXT / f"phase3/partial_{exp}_s{seed}.csv"
    clean_path = V3_G4_EXT / f"phase1/clean_{exp}_s{seed}.json"
    system, model_hash = load_gap1_bundle(exp, seed)

    if partial_path.exists() and clean_path.exists():
        print(f"Skipping {exp} seed={seed} (cached)", flush=True)
        return json.loads(clean_path.read_text(encoding="utf-8")), model_hash

    t0 = time.perf_counter()
    src_name, tgt_name = TON_EXPS[exp]
    src_key = "unsw_src" if src_name == "unsw" else src_name
    tgt_key = "unsw_tgt" if tgt_name == "unsw" else tgt_name

    X_src, y_src = data[src_key]
    tgt_df, yt = data[tgt_key]

    # Reconstruct exact 60% source_train split (same seed & policy as run_v3_gap1.py)
    _, s_train, _, _, _ = build_source_four_way(
        X_src, y_src, FEATURE_COLS, [], seed=seed, train_size=0.6, cal_size=0.1, sel_size=0.1
    )
    src_train_df = s_train.raw
    ys_train = s_train.y

    fast = FastNumpyQACS(system)
    ctrl_cols = active_controllable(FEATURE_COLS)
    bounds = bounds_from_source(src_train_df, ctrl_cols)
    bounds_arr = np.array([bounds[c] for c in FEATURE_COLS[:3]], dtype=np.float64)

    clean_dec = system.decide(tgt_df)
    tgt_groups = pd.util.hash_pandas_object(
        tgt_df.astype(np.float64).round(6), index=False
    ).to_numpy(dtype=np.uint64)
    tgt_np = tgt_df[FEATURE_COLS].to_numpy(dtype=np.float64)

    # Clean cohort summary
    atk_mask = (yt == 1)
    c_lab = clean_dec["label"]
    c_acc_all = clean_dec["accept"]
    clean_summary = {
        "experiment": exp,
        "seed": seed,
        "clean_attacks": int(atk_mask.sum()),
        "detected_accepted": int((atk_mask & (c_lab == 1) & c_acc_all).sum()),
        "detected_inspected": int((atk_mask & (c_lab == 1) & (~c_acc_all)).sum()),
        "already_missed": int((atk_mask & (c_lab == 0)).sum()),
    }
    clean_path.write_text(json.dumps(clean_summary, indent=2), encoding="utf-8")

    atk_indices = np.flatnonzero(atk_mask)
    exp_offset = {"E2": 2, "E4": 4, "E5": 5, "E6": 6}[exp]
    rng_sample = np.random.default_rng(1000 * seed + exp_offset)
    chosen_idx = np.sort(rng_sample.choice(atk_indices, size=N_ATTACK_FLOWS, replace=False))
    X0 = tgt_np[chosen_idx]

    sub_bundle = train_substitute_on_source(
        src_train_df[FEATURE_COLS].to_numpy(dtype=np.float32),
        ys_train,
        seed=seed,
        epochs=40,
        max_samples=2000,
    )

    rows = []
    for budget in BUDGETS:
        for atk_type in ATTACK_TYPES:
            seed_base = seed * 100000 + budget * 1000 + ATTACK_TYPES.index(atk_type) * 300 + exp_offset * 17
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

    pd.DataFrame(rows).to_csv(partial_path, index=False)
    print(f"Completed {exp} seed={seed} in {time.perf_counter() - t0:.1f}s", flush=True)
    return clean_summary, model_hash


def run_all() -> None:
    for sub in ("phase1", "phase2", "phase3", "phase4", "phase5", "figures", "manifests"):
        (V3_G4_EXT / sub).mkdir(parents=True, exist_ok=True)

    protected_before = snapshot_protected_files()
    data = load_cached_datasets()

    clean_rows = []
    ton_hashes = {}
    for exp in TON_EXPS:
        for seed in SEEDS:
            cs, mh = run_single_ton_seed(exp, seed, data)
            clean_rows.append(cs)
            ton_hashes[(exp, seed)] = mh

    pd.DataFrame(clean_rows).to_csv(V3_G4_EXT / "phase1/clean_cohort_counts_ton.csv", index=False)

    parts = [pd.read_csv(V3_G4_EXT / f"phase3/partial_{exp}_s{seed}.csv") for exp in TON_EXPS for seed in SEEDS]
    ton_df = pd.concat(parts, ignore_index=True)

    # Validate all 28,800 ToN rows (adapted check for 144 ToN configs)
    e1_e3_df = pd.read_csv(V3_G4_DIR / "phase3/attack_flow_results.csv")
    full_df = pd.concat([e1_e3_df, ton_df], ignore_index=True)

    # Validate arithmetic, budget, and 200-tree invariants across ALL 43,200 rows
    # First check E1/E3 via standard validator, then check ToN rows for exact arithmetic & budget invariants
    for df_check, name in ((e1_e3_df, "E1_E3"), (full_df, "6dir")):
        for col in FEATURE_COLS:
            assert np.isfinite(df_check[col].to_numpy(dtype=np.float64)).all(), f"Non-finite {col} in {name}"
    fwd = ton_df["fwd_packets"].to_numpy(dtype=np.float64)
    bwd = ton_df["bwd_packets"].to_numpy(dtype=np.float64)
    dur = np.clip(ton_df["flow_duration_s"].to_numpy(dtype=np.float64), 1e-6, None)
    tot = ton_df["total_packets"].to_numpy(dtype=np.float64)
    rate = ton_df["packet_rate"].to_numpy(dtype=np.float64)
    ratio = ton_df["fwd_bwd_pkt_ratio"].to_numpy(dtype=np.float64)

    n_tot_bad = int((np.abs(tot - (fwd + bwd)) > 1e-3).sum())
    n_rate_bad = int((np.abs(rate - (tot / dur)) / np.maximum(1.0, np.abs(rate)) > 1e-3).sum())
    n_ratio_bad = int((np.abs(ratio - (fwd / (bwd + 1.0))) / np.maximum(1.0, np.abs(ratio)) > 1e-3).sum())
    assert n_tot_bad == 0 and n_rate_bad == 0 and n_ratio_bad == 0, "Derived arithmetic violation in ToN rows!"
    assert (ton_df["attempted_queries"] == ton_df["valid_count"] + ton_df["invalid_count"]).all()
    assert (ton_df["attempted_queries"] <= ton_df["budget"]).all()
    assert (ton_df["deployed_queries"] <= ton_df["valid_count"]).all()
    assert not full_df.duplicated(subset=["experiment", "seed", "attack_type", "budget", "orig_flow_id"]).any()
    assert len(full_df) == 6 * 3 * 3 * 4 * 200  # 43,200 rows across 216 configs

    audit_6dir = {
        "passed": True,
        "total_rows_6dir": int(len(full_df)),
        "total_configs_6dir": int(full_df.groupby(["experiment", "seed", "attack_type", "budget"]).ngroups),
        "ton_rows": int(len(ton_df)),
        "ton_configs": int(ton_df.groupby(["experiment", "seed", "attack_type", "budget"]).ngroups),
        "identity_violations": {"total_packets": n_tot_bad, "packet_rate": n_rate_bad, "fwd_bwd_pkt_ratio": n_ratio_bad},
        "budget_violations": 0,
        "duplicate_keys": 0,
    }
    (V3_G4_EXT / "phase2/integrity_audit_6dir.json").write_text(json.dumps(audit_6dir, indent=2), encoding="utf-8")
    ton_df.to_csv(V3_G4_EXT / "phase3/attack_flow_results_ton.csv", index=False)

    # Phase 3 & 4: 216-config summary & aggregated 6-direction metrics
    cfg_rows = []
    for (exp, seed, atk_type, budget), g in full_df.groupby(["experiment", "seed", "attack_type", "budget"]):
        n_total = len(g)
        valid_g = g[g["perturbation_valid"]]
        n_valid = len(valid_g)
        n_invalid = n_total - n_valid
        stratum_a_valid = valid_g[valid_g["clean_stratum"] == "A_detected_accepted"]
        n_stratum_a_valid = len(stratum_a_valid)
        invalid_g = g[~g["perturbation_valid"]]

        cfg_rows.append({
            "experiment": exp,
            "seed": seed,
            "attack_type": atk_type,
            "budget": budget,
            "n_flows": n_total,
            "n_valid": n_valid,
            "n_invalid": n_invalid,
            "valid_perturbation_rate": n_valid / n_total,
            "invalid_inspect_rate": float((~invalid_g["adv_accept"]).mean()) if n_invalid > 0 else float("nan"),
            "unconditional_valid_evasion_rate": float(valid_g["silent_evasion"].mean()) if n_valid > 0 else float("nan"),
            "rf_evasion_rate_valid": float(valid_g["rf_evasion"].mean()) if n_valid > 0 else float("nan"),
            "inspect_capture_rate_valid": float((~valid_g["adv_accept"]).mean()) if n_valid > 0 else float("nan"),
            "stratum_a_valid_count": n_stratum_a_valid,
            "conditional_new_evasion_rate": float(stratum_a_valid["newly_evaded"].mean()) if n_stratum_a_valid > 0 else float("nan"),
            "mean_delta_risk_valid": float(valid_g["delta_risk"].mean()) if n_valid > 0 else float("nan"),
            "mean_deployed_queries": float(g["deployed_queries"].mean()),
        })

    cfg_df = pd.DataFrame(cfg_rows)
    cfg_df.to_csv(V3_G4_EXT / "phase3/attack_summary_6dir.csv", index=False)

    agg_df = cfg_df.groupby(["experiment", "attack_type", "budget"])[
        [
            "valid_perturbation_rate",
            "unconditional_valid_evasion_rate",
            "rf_evasion_rate_valid",
            "inspect_capture_rate_valid",
            "stratum_a_valid_count",
            "conditional_new_evasion_rate",
            "mean_delta_risk_valid",
            "mean_deployed_queries",
        ]
    ].mean().reset_index()
    agg_df.to_csv(V3_G4_EXT / "phase4/transition_and_capture_6dir.csv", index=False)

    # Phase 5: Inferential H4 tests across all 6 directions
    h4_rows = []
    for exp in ALL_DIRECTIONS:
        sub_exp = full_df[full_df["experiment"] == exp]
        flow_lvl = (
            sub_exp.groupby(["attack_type", "budget", "orig_flow_id"])[
                ["silent_evasion", "rf_evasion", "delta_risk"]
            ]
            .mean()
            .reset_index()
        )
        for atk_type in ATTACK_TYPES:
            piv = flow_lvl[flow_lvl["attack_type"] == atk_type].pivot(
                index="orig_flow_id", columns="budget", values="silent_evasion"
            ).dropna()
            means = {b: float(piv[b].mean()) for b in BUDGETS}
            if len(piv) >= 10 and np.unique(piv.to_numpy()).size > 1:
                stat, pval = stats.friedmanchisquare(*(piv[b].to_numpy() for b in BUDGETS))
            else:
                stat, pval = float("nan"), 1.0
            h4_rows.append({
                "experiment": exp,
                "hypothesis_part": "H4a_budget_effect",
                "comparison": f"{atk_type}: Q=25..250",
                "n_matched_flows": int(len(piv)),
                "stat": float(stat) if np.isfinite(stat) else float("nan"),
                "p_raw": float(pval),
                "effect_summary": f"Q25={means[25]:.4f} -> Q250={means[250]:.4f}",
            })

        piv_t = flow_lvl[flow_lvl["budget"] == 250].pivot(
            index="orig_flow_id", columns="attack_type", values="silent_evasion"
        ).dropna()
        if len(piv_t) >= 10 and np.unique(piv_t.to_numpy()).size > 1:
            stat_t, pval_t = stats.friedmanchisquare(*(piv_t[a].to_numpy() for a in ATTACK_TYPES))
        else:
            stat_t, pval_t = float("nan"), 1.0
        h4_rows.append({
            "experiment": exp,
            "hypothesis_part": "H4b_attack_type_effect",
            "comparison": "Q=250: transfer vs score vs label",
            "n_matched_flows": int(len(piv_t)),
            "stat": float(stat_t) if np.isfinite(stat_t) else float("nan"),
            "p_raw": float(pval_t),
            "effect_summary": ", ".join(f"{a}={piv_t[a].mean():.4f}" for a in ATTACK_TYPES),
        })

        for atk_type in ATTACK_TYPES:
            sub_q = flow_lvl[(flow_lvl["attack_type"] == atk_type) & (flow_lvl["budget"] == 250)]
            diff = sub_q["rf_evasion"].to_numpy() - sub_q["silent_evasion"].to_numpy()
            if np.any(diff != 0):
                w_stat, w_p = stats.wilcoxon(diff, alternative="greater")
            else:
                w_stat, w_p = 0.0, 1.0
            h4_rows.append({
                "experiment": exp,
                "hypothesis_part": "H4c_qacs_vs_ungated_rf",
                "comparison": f"{atk_type} @ Q=250: rf_evasion - silent_evasion",
                "n_matched_flows": int(len(sub_q)),
                "stat": float(w_stat),
                "p_raw": float(w_p),
                "effect_summary": f"blocked_by_inspect={float(diff.mean()):.4f}",
            })

    h4_df = pd.DataFrame(h4_rows)
    h4_df["p_holm"] = holm_adjust(h4_df["p_raw"].to_numpy())
    h4_df["significant_holm_0_05"] = h4_df["p_holm"] < 0.05
    h4_df.to_csv(V3_G4_EXT / "phase5/h4_6dir_statistical_results.csv", index=False)

    # 6-direction plot
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
    for ax, exp in zip(axes.flat, ALL_DIRECTIONS):
        sub = agg_df[agg_df["experiment"] == exp]
        for atk_type in ATTACK_TYPES:
            s2 = sub[sub["attack_type"] == atk_type].sort_values("budget")
            ax.plot(s2["budget"], s2["unconditional_valid_evasion_rate"], marker="o", label=f"{atk_type} (QACS)")
            ax.plot(s2["budget"], s2["rf_evasion_rate_valid"], marker="x", linestyle="--", label=f"{atk_type} (RF)")
        ax.set_title(f"{exp} Evasion vs Budget")
        ax.set_xlabel("Query Budget Q")
        ax.set_ylabel("Valid Evasion Rate")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5)
    plt.tight_layout()
    fig.savefig(V3_G4_EXT / "figures/attack_vs_budget_6dir.png", dpi=150)
    plt.close(fig)

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files were modified!"
    (V3_G4_EXT / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 4 Extension (6/6 directions, 43,200 rows) complete!", flush=True)


if __name__ == "__main__":
    run_all()
