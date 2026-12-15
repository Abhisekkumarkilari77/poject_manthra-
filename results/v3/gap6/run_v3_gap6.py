"""Step 3 — Gap 6 V3: 6-Direction Risk-Triggered XAI & Decoupled tau_e Study."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))

from common_v3_loader import (  # noqa: E402
    holm_adjust,
    iter_all_18_bundles,
    snapshot_protected_files,
)
from src.explainability.explanation_trigger import choose_tau_e  # noqa: E402
from src.explainability.reliability import deletion_fidelity  # noqa: E402
from src.explainability.shap_explainer import RFShap  # noqa: E402

OUT_DIR = ROOT / "results/v3/gap6"
N_XAI_FLOWS = 200


def eval_strategy(system, shap_exp, raw_sub: pd.DataFrame, X_sub: np.ndarray, mask: np.ndarray, bg_mean: np.ndarray, seed: int) -> dict:
    t0 = time.perf_counter()
    dec = system.decide(raw_sub)
    t_inf = time.perf_counter() - t0

    idx = np.flatnonzero(mask)
    t1 = time.perf_counter()
    phi = shap_exp.phi(X_sub[idx]) if len(idx) > 0 else np.empty((0, X_sub.shape[1]), dtype=np.float32)
    t_shap = time.perf_counter() - t1

    total_ms = ((t_inf + t_shap) / len(raw_sub)) * 1000.0
    inspected = ~dec["accept"]
    capture = float(mask[inspected].mean()) if inspected.any() else 1.0

    # Flagged deletion fidelity on inspected subset
    insp_idx = np.flatnonzero(inspected)
    if len(insp_idx) > 0 and len(idx) > 0:
        # Map inspected indices into phi
        pos_map = {int(orig): p for p, orig in enumerate(idx)}
        common_orig = [int(i) for i in insp_idx if int(i) in pos_map]
        if common_orig:
            phi_insp = np.vstack([phi[pos_map[i]] for i in common_orig])
            fid = deletion_fidelity(system.clf, X_sub[common_orig], phi_insp, bg_mean, k=3, seed=seed)["fidelity_gap"]
        else:
            fid = float("nan")
    else:
        fid = float("nan")

    return {
        "shap_time_s": float(t_shap),
        "total_time_s": float(t_inf + t_shap),
        "mean_latency_ms": float(total_ms),
        "pct_explained": float(mask.mean()),
        "inspection_capture": capture,
        "flagged_fidelity_gap": float(fid),
        "n_explained": int(len(idx)),
        "n_inspected": int(inspected.sum()),
    }


def run_all() -> None:
    for sub in ("tables", "figures", "manifests"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    protected_before = snapshot_protected_files()

    rows = []
    for exp, src_name, tgt_name, seed, bundle, test in iter_all_18_bundles():
        t0 = time.perf_counter()
        system = bundle["system"]
        s_train = bundle["s_train"]
        s_sel = bundle["s_val"]

        rng = np.random.default_rng(seed * 100 + 6)
        pick = np.sort(rng.choice(len(test.raw), size=min(N_XAI_FLOWS, len(test.raw)), replace=False))
        raw_sub = test.raw.iloc[pick].reset_index(drop=True)
        X_sub = test.X[pick]

        shap_exp = RFShap(system.clf, s_train.X, max_bg=50, seed=seed, feature_names=list(raw_sub.columns))
        bg_mean = shap_exp.bg.mean(axis=0)

        dec_sel = system.decide(s_sel.raw)
        tau_e_frozen = choose_tau_e(dec_sel["R"], dec_sel["hard_invalid"], s_sel, budget=0.2)

        dec_sub = system.decide(raw_sub)
        elig_sub = (~dec_sub["hard_invalid"].astype(bool)) & np.isfinite(dec_sub["R"])

        # Unlabeled target-quantile 80% coverage (Protocol C) + top 20% risk trigger (tau_e)
        tau_q80 = float(np.quantile(dec_sub["R"][elig_sub], 0.80))
        tau_e_q20 = float(np.quantile(dec_sub["R"][elig_sub], 0.80))
        accept_q80 = elig_sub & (dec_sub["R"] <= tau_q80)

        masks = {
            "always_on": np.ones(len(raw_sub), dtype=bool),
            "event_triggered": ~dec_sub["accept"],
            "risk_triggered_frozen": (dec_sub["R"] > tau_e_frozen) | (~dec_sub["accept"]),
            "risk_triggered_adaptive_q80": (dec_sub["R"] > tau_e_q20) | (~accept_q80),
        }

        order = list(masks.keys())
        rng.shuffle(order)
        for strat in order:
            res = eval_strategy(system, shap_exp, raw_sub, X_sub, masks[strat], bg_mean, seed)
            rows.append({
                "experiment": exp, "source": src_name, "target": tgt_name, "seed": seed,
                "strategy": strat, "n_flows": len(raw_sub), **res,
            })
        print(f"Gap 6 V3 {exp} seed={seed} done in {time.perf_counter()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "tables/xai_latency_6dir.csv", index=False)

    # Evaluate H6 savings vs always_on across 6 directions & 18 runs
    piv_t = df.pivot(index=["experiment", "seed"], columns="strategy", values="shap_time_s")
    piv_l = df.pivot(index=["experiment", "seed"], columns="strategy", values="mean_latency_ms")
    piv_f = df.pivot(index=["experiment", "seed"], columns="strategy", values="flagged_fidelity_gap")

    h6_rows = []
    for strat in ("event_triggered", "risk_triggered_frozen", "risk_triggered_adaptive_q80"):
        sav_t = (piv_t["always_on"] - piv_t[strat]) / piv_t["always_on"]
        sav_l = (piv_l["always_on"] - piv_l[strat]) / piv_l["always_on"]
        fid_diff = (piv_f["always_on"] - piv_f[strat]).abs().dropna()

        # Direction-level means
        dir_t = piv_t.groupby("experiment").mean()
        dir_sav_t = (dir_t["always_on"] - dir_t[strat]) / dir_t["always_on"]
        w_t, p_t = stats.wilcoxon(dir_sav_t, alternative="greater") if (dir_sav_t != 0).any() else (0.0, 1.0)

        w_r, p_r = stats.wilcoxon(sav_t, alternative="greater") if (sav_t != 0).any() else (0.0, 1.0)
        h6_rows.append({
            "strategy": strat,
            "mean_shap_saving_pct": float(sav_t.mean() * 100.0),
            "min_shap_saving_pct": float(sav_t.min() * 100.0),
            "mean_latency_saving_pct": float(sav_l.mean() * 100.0),
            "min_latency_saving_pct": float(sav_l.min() * 100.0),
            "max_abs_fidelity_diff": float(fid_diff.max()) if len(fid_diff) else float("nan"),
            "p_dir_6": float(p_t),
            "p_run_18": float(p_r),
            "meets_10pct_all_runs": bool((sav_t >= 0.10).all() and (sav_l >= 0.10).all()),
        })

    h6_df = pd.DataFrame(h6_rows)
    h6_df["p_holm_run18"] = holm_adjust(h6_df["p_run_18"].to_numpy())
    h6_df.to_csv(OUT_DIR / "tables/h6_statistical_results.csv", index=False)

    # Bar plot across 6 directions
    summary = df.groupby(["experiment", "strategy"])["mean_latency_ms"].mean().unstack("strategy")
    ax = summary[["always_on", "risk_triggered_frozen", "risk_triggered_adaptive_q80"]].plot(kind="bar", figsize=(9, 4.2))
    ax.set_ylabel("Mean Per-Flow Latency (ms)")
    ax.set_title("Gap 6 V3: XAI Latency Across All 6 Directions (E1-E6)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "figures/xai_latency_6dir.png", dpi=150)
    plt.close()

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files modified!"
    (OUT_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 6 V3 (18 runs) complete!", flush=True)


if __name__ == "__main__":
    run_all()
