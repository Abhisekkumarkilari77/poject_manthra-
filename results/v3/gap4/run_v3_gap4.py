"""Gap 4 V3 — Batched-Query Phases 2-6 Scientific Robustness Evaluation Pipeline.

Steps all 200 independent flows together per query budget step (using per-flow
RNGs and QueryBudgets) so RandomForest.predict_proba and KNN.kneighbors run in
batches of <=200 instead of 1-row loops, with per-seed incremental checkpoints.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.attacks.attack_evaluation import active_controllable, bounds_from_source  # noqa: E402
from src.attacks.query_budget import QueryBudget  # noqa: E402
from src.attacks.transfer_attack import train_substitute_on_source  # noqa: E402
from src.evaluation.replay import load_bundle, sealed_runs  # noqa: E402
from validate_robustness_package import (  # noqa: E402
    FEATURE_COLS,
    row_input_sha256,
    validate_robustness_dataframe,
)

V3_G4_DIR = ROOT / "results/v3/gap4"
DIRECTIONS = ("E1", "E3")
SEEDS = (11, 22, 42)
BUDGETS = (25, 50, 100, 250)
ATTACK_TYPES = ("transfer", "score", "label")
N_ATTACK_FLOWS = 200
CTRL_INDICES = (0, 1, 2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected_files() -> dict:
    protected = {}
    for top in ("src", "scripts", "configs", "docs", "models", "tests"):
        base = ROOT / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                protected[p.relative_to(ROOT).as_posix()] = {
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return protected


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p_values)
    p_sorted = np.asarray(p_values, dtype=np.float64)[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * (m - np.arange(m))))
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


class FastNumpyQACS:
    """Zero-DataFrame exact mirror of QACSIDS.decide + ConstraintValidator for the 6-feature space."""

    def __init__(self, system):
        self.clf = system.clf
        self.cal = system.cal
        self.knn = system.dom.nn
        self.dom_scale = float(system.dom.scale)
        self.wu, self.wd, self.wv = (float(x) for x in system.cfg.weights)
        self.tau = float(system.cfg.tau)
        self.threshold = float(system.cfg.threshold)

        num_pipe = system.pre.inner.named_transformers_["num"]
        self.imp_stats = np.asarray(num_pipe.named_steps["imp"].statistics_, dtype=np.float64)
        sc = num_pipe.named_steps["sc"]
        self.sc_center = np.asarray(sc.center_, dtype=np.float64)
        self.sc_scale = np.asarray(sc.scale_, dtype=np.float64)

    @staticmethod
    def recompute_derived_np(x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float64, copy=True)
        dur, fwd, bwd = out[0], out[1], out[2]
        tot = np.float32(fwd + bwd)
        rate = np.float32(float(tot) / max(dur, 1e-6))
        ratio = np.float32(fwd / (bwd + 1.0))
        out[3] = float(tot)
        out[4] = float(rate)
        out[5] = float(ratio)
        return out

    @staticmethod
    def check_valid_np(x: np.ndarray) -> tuple[float, bool]:
        dur, fwd, bwd, _, rate, _ = x
        if not np.isfinite(x).all():
            return 1.0, True
        hard = (dur < 0.0) or (fwd < 0.0) or (bwd < 0.0)
        n_appl = 2
        n_fail = int(dur < 0.0) + int((fwd < 0.0) or (bwd < 0.0))
        if dur > 1e-6:
            n_appl += 1
            if rate < 0.0:
                n_fail += 1
        return float(n_fail / n_appl), hard

    def decide_batch(self, X_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized decision over (N, 6) raw feature matrix."""
        n = len(X_raw)
        v_arr = np.empty(n, dtype=np.float64)
        hard_arr = np.empty(n, dtype=bool)
        for i in range(n):
            v_arr[i], hard_arr[i] = self.check_valid_np(X_raw[i])

        X_imp = np.where(np.isnan(X_raw), self.imp_stats, X_raw)
        X_sc = ((X_imp - self.sc_center) / self.sc_scale).astype(np.float32)
        p_raw = self.clf.predict_proba(X_sc)[:, 1]
        p = self.cal.predict(p_raw) if self.cal is not None else p_raw
        p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
        u = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
        dists, _ = self.knn.kneighbors(X_sc)
        d = np.clip(dists.mean(axis=1) / self.dom_scale, 0.0, 1.0)
        r = self.wu * u + self.wd * d + self.wv * v_arr
        lab = (p >= self.threshold).astype(np.int64)
        acc = (r <= self.tau) & (~hard_arr)
        return lab, acc, p, r, u, d, v_arr, hard_arr


def perturb_np(x: np.ndarray, bounds_arr: np.ndarray, scale: float, rng: np.random.Generator) -> np.ndarray:
    cand = x.copy()
    for idx in CTRL_INDICES:
        lo, hi = bounds_arr[idx]
        v = float(cand[idx]) * (1.0 + float(rng.normal(0.0, scale)))
        v = min(max(v, lo), hi)
        cand[idx] = float(round(v)) if idx in (1, 2) else v
    return FastNumpyQACS.recompute_derived_np(cand)


def run_transfer_batch(fast: FastNumpyQACS, sub_bundle: tuple, X0: np.ndarray, bounds_arr: np.ndarray, budget: int, eps: float = 0.5):
    m, mu, sd = sub_bundle[:3]
    n = len(X0)
    mu32 = mu.astype(np.float32)
    sd32 = sd.astype(np.float32)
    adv_X = np.empty_like(X0)
    accts = []
    for i in range(n):
        qb = QueryBudget(budget)
        qb.begin_attempt()
        x_norm = (X0[i].astype(np.float32) - mu32) / sd32
        xt = torch.tensor(x_norm, dtype=torch.float32, requires_grad=True)
        m(xt.unsqueeze(0)).sum().backward()
        mask = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        x_adv = xt.detach() - eps * xt.grad.sign() * mask
        cand = (x_adv.numpy() * sd32 + mu32).astype(np.float64)
        for idx in CTRL_INDICES:
            lo, hi = bounds_arr[idx]
            v = min(max(float(cand[idx]), lo), hi)
            cand[idx] = float(round(v)) if idx in (1, 2) else v
        cand = FastNumpyQACS.recompute_derived_np(cand)
        v, hard = fast.check_valid_np(cand)
        if hard or v != 0.0:
            qb.record_invalid()
        else:
            qb.record_valid()
            qb.record_deployed_query()
        qb.validate()
        adv_X[i] = cand
        accts.append(qb.to_dict())
    return adv_X, accts


def run_score_batch(fast: FastNumpyQACS, X0: np.ndarray, bounds_arr: np.ndarray, budget: int, seed_base: int, scale: float = 0.2):
    n = len(X0)
    qbs = [QueryBudget(budget) for _ in range(n)]
    rngs = [np.random.default_rng(seed_base + i) for i in range(n)]
    best = X0.copy()
    best_valid = [None] * n
    best_p = np.ones(n, dtype=np.float64)
    done = np.zeros(n, dtype=bool)
    final_X = X0.copy()

    for _ in range(budget):
        active_idx = np.flatnonzero(~done)
        if len(active_idx) == 0:
            break
        valid_indices = []
        valid_cands = []
        for i in active_idx:
            cand = perturb_np(best[i], bounds_arr, scale, rngs[i])
            qbs[i].begin_attempt()
            v, hard = fast.check_valid_np(cand)
            if hard or v != 0.0:
                qbs[i].record_invalid()
                continue
            qbs[i].record_valid()
            qbs[i].record_deployed_query()
            best_valid[i] = cand
            valid_indices.append(i)
            valid_cands.append(cand)

        if valid_cands:
            batch_X = np.vstack(valid_cands)
            labs, accs, ps, _, _, _, _, _ = fast.decide_batch(batch_X)
            for k, i in enumerate(valid_indices):
                if ps[k] < best_p[i]:
                    best[i] = valid_cands[k]
                    best_p[i] = float(ps[k])
                if labs[k] == 0 and accs[k]:
                    done[i] = True
                    final_X[i] = valid_cands[k]

    for i in range(n):
        qbs[i].validate()
        if not done[i]:
            final_X[i] = best_valid[i] if best_valid[i] is not None else best[i]
    return final_X, [qb.to_dict() for qb in qbs]


def run_label_batch(fast: FastNumpyQACS, X0: np.ndarray, bounds_arr: np.ndarray, budget: int, seed_base: int, scale0: float = 0.3):
    n = len(X0)
    qbs = [QueryBudget(budget) for _ in range(n)]
    rngs = [np.random.default_rng(seed_base + i) for i in range(n)]
    best = X0.copy()
    best_valid = [None] * n
    scales = np.full(n, scale0, dtype=np.float64)
    done = np.zeros(n, dtype=bool)
    final_X = X0.copy()

    for _ in range(budget):
        active_idx = np.flatnonzero(~done)
        if len(active_idx) == 0:
            break
        valid_indices = []
        valid_cands = []
        for i in active_idx:
            cand = perturb_np(best[i], bounds_arr, float(scales[i]), rngs[i])
            qbs[i].begin_attempt()
            v, hard = fast.check_valid_np(cand)
            if hard or v != 0.0:
                qbs[i].record_invalid()
                continue
            qbs[i].record_valid()
            qbs[i].record_deployed_query()
            best_valid[i] = cand
            valid_indices.append(i)
            valid_cands.append(cand)

        if valid_cands:
            batch_X = np.vstack(valid_cands)
            labs, accs, _, _, _, _, _, _ = fast.decide_batch(batch_X)
            for k, i in enumerate(valid_indices):
                if labs[k] == 0 and accs[k]:
                    done[i] = True
                    final_X[i] = valid_cands[k]
                else:
                    if labs[k] == 0:
                        best[i] = valid_cands[k]
                    scales[i] = max(float(scales[i]) * 0.95, 0.02)

    for i in range(n):
        qbs[i].validate()
        if not done[i]:
            final_X[i] = best_valid[i] if best_valid[i] is not None else best[i]
    return final_X, [qb.to_dict() for qb in qbs]


def run_single_seed(exp: str, seed: int) -> tuple[str, int, str]:
    partial_path = V3_G4_DIR / f"phase3/partial_{exp}_s{seed}.csv"
    runs = sealed_runs(ROOT)
    m = runs[(exp, seed)]
    bundle, test = load_bundle(m, ROOT)
    system = bundle["system"]
    model_hash = bundle["lineage"]["model_hash"]

    if partial_path.exists():
        print(f"Skipping {exp} seed={seed} (cached partial CSV)", flush=True)
        return exp, seed, model_hash

    t0 = time.perf_counter()
    fast = FastNumpyQACS(system)
    src_train_df = bundle["s_train"].raw
    ys_train = bundle["s_train"].y
    tgt_df = test.raw
    yt = test.y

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
    rng_sample = np.random.default_rng(1000 * seed + (1 if exp == "E1" else 3))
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
            seed_base = seed * 100000 + budget * 1000 + ATTACK_TYPES.index(atk_type) * 300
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
    return exp, seed, model_hash


def run_all() -> None:
    for sub in ("phase2", "phase3", "phase4", "phase5", "figures", "manifests"):
        (V3_G4_DIR / sub).mkdir(parents=True, exist_ok=True)

    protected_before = snapshot_protected_files()

    tasks = [(exp, seed) for exp in DIRECTIONS for seed in SEEDS]
    expected_model_hashes = {}
    for exp, seed in tasks:
        _, _, mh = run_single_seed(exp, seed)
        expected_model_hashes[(exp, seed)] = mh

    parts = [pd.read_csv(V3_G4_DIR / f"phase3/partial_{exp}_s{seed}.csv") for exp, seed in tasks]
    flow_df = pd.concat(parts, ignore_index=True)

    audit_res = validate_robustness_dataframe(
        flow_df, expected_model_hashes=expected_model_hashes, expected_rows_per_config=N_ATTACK_FLOWS
    )
    (V3_G4_DIR / "phase2/integrity_audit.json").write_text(json.dumps(audit_res, indent=2), encoding="utf-8")
    flow_df.to_csv(V3_G4_DIR / "phase3/attack_flow_results.csv", index=False)

    cfg_rows = []
    for (exp, seed, atk_type, budget), g in flow_df.groupby(["experiment", "seed", "attack_type", "budget"]):
        n_total = len(g)
        valid_g = g[g["perturbation_valid"]]
        n_valid = len(valid_g)
        n_invalid = n_total - n_valid
        stratum_a_valid = valid_g[valid_g["clean_stratum"] == "A_detected_accepted"]
        n_stratum_a_valid = len(stratum_a_valid)

        invalid_g = g[~g["perturbation_valid"]]
        invalid_inspect_rate = float((~invalid_g["adv_accept"]).mean()) if n_invalid > 0 else float("nan")

        cfg_rows.append({
            "experiment": exp,
            "seed": seed,
            "attack_type": atk_type,
            "budget": budget,
            "n_flows": n_total,
            "n_valid": n_valid,
            "n_invalid": n_invalid,
            "valid_perturbation_rate": n_valid / n_total,
            "invalid_inspect_rate": invalid_inspect_rate,
            "unconditional_valid_evasion_rate": float(valid_g["silent_evasion"].mean()) if n_valid > 0 else float("nan"),
            "rf_evasion_rate_valid": float(valid_g["rf_evasion"].mean()) if n_valid > 0 else float("nan"),
            "inspect_capture_rate_valid": float((~valid_g["adv_accept"]).mean()) if n_valid > 0 else float("nan"),
            "stratum_a_valid_count": n_stratum_a_valid,
            "conditional_new_evasion_rate": float(stratum_a_valid["newly_evaded"].mean()) if n_stratum_a_valid > 0 else float("nan"),
            "mean_delta_risk_valid": float(valid_g["delta_risk"].mean()) if n_valid > 0 else float("nan"),
            "mean_deployed_queries": float(g["deployed_queries"].mean()),
        })

    cfg_df = pd.DataFrame(cfg_rows)
    cfg_df.to_csv(V3_G4_DIR / "phase3/attack_summary.csv", index=False)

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
    agg_df.to_csv(V3_G4_DIR / "phase4/transition_and_capture_metrics.csv", index=False)

    h4_rows = []
    for exp in DIRECTIONS:
        sub_exp = flow_df[flow_df["experiment"] == exp]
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
    h4_df.to_csv(V3_G4_DIR / "phase5/h4_statistical_results.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, exp in zip(axes, DIRECTIONS):
        sub = agg_df[agg_df["experiment"] == exp]
        for atk_type in ATTACK_TYPES:
            s2 = sub[sub["attack_type"] == atk_type].sort_values("budget")
            ax.plot(s2["budget"], s2["unconditional_valid_evasion_rate"], marker="o", label=f"{atk_type} (QACS silent)")
            ax.plot(s2["budget"], s2["rf_evasion_rate_valid"], marker="x", linestyle="--", label=f"{atk_type} (Ungated RF)")
        ax.set_title(f"{exp} Query-Limited Evasion (200-Tree)")
        ax.set_xlabel("Query Budget Q")
        ax.set_ylabel("Valid Evasion Rate")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(V3_G4_DIR / "figures/attack_vs_budget_v3.png", dpi=150)
    plt.close(fig)

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files were modified!"
    (V3_G4_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 4 V3 pipeline complete! Total flow rows:", len(flow_df))


if __name__ == "__main__":
    run_all()
