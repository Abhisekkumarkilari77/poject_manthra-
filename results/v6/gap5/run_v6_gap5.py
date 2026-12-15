"""QACS-IDS V6 Task 3 — Complete Gap 5 SHAP Reliability Evaluation (E2, E4, E5, E6 + Merge E1, E3).

Runs single-lineage 200-tree RFShap evaluation across all 4 conditions
(clean_source, small_noise, cross_benchmark, valid_adversarial) for E2, E4, E5, E6
using the V6 Gap 4 attack_flow_results_all6.csv, then merges with verified E1/E3.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))
sys.path.insert(0, str(ROOT / "results/v3/gap5"))

from common_v3_loader import FEATURES_6, holm_adjust, iter_all_18_bundles, snapshot_protected_files  # noqa: E402
from src.explainability.reliability import consistency, cosine, rank_corr, topk  # noqa: E402
from src.explainability.shap_explainer import RFShap  # noqa: E402

OUT_DIR = ROOT / "results/v6/gap5"
GAP4_ALL_CSV = ROOT / "results/v6/gap4/attack_flow_results_all6.csv"
MISSING_EXPS = ("E2", "E4", "E5", "E6")
SEEDS = (11, 22, 42)
CONDITIONS = ("clean_source", "small_noise", "cross_benchmark", "valid_adversarial")


def sha_arr(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dur = np.maximum(out["flow_duration_s"].to_numpy(dtype=np.float64), 1e-6)
    fwd = out["fwd_packets"].to_numpy(dtype=np.float64)
    bwd = out["bwd_packets"].to_numpy(dtype=np.float64)
    tot = fwd + bwd
    out["total_packets"] = tot.astype(np.float32)
    out["packet_rate"] = (tot / dur).astype(np.float32)
    out["fwd_bwd_pkt_ratio"] = (fwd / (bwd + 1.0)).astype(np.float32)
    return out


def noise_control(base: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 10000)
    x = base.copy()
    for col in FEATURES_6[:3]:
        vals = x[col].to_numpy(dtype=np.float64)
        delta = rng.normal(0.0, 0.01, size=len(vals)) * np.maximum(np.abs(vals), 1e-6)
        x[col] = np.maximum(vals + delta, 0.0)
    x[FEATURES_6[1:3]] = x[FEATURES_6[1:3]].round()
    return recompute_derived(x)


def overlaps(a: np.ndarray, b: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    left = topk(a, k)
    right = topk(b, k)
    common = (left[:, :, None] == right[:, None, :]).any(axis=2).sum(axis=1)
    return common / (2 * k - common), common / k


def gaps_fidelity(rf, x: np.ndarray, phi: np.ndarray, bg: np.ndarray, random_cols: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    baseline = rf.predict_proba(x)[:, 1]

    def shift(indices):
        masked = x.copy()
        masked[np.arange(len(x))[:, None], indices] = bg[indices]
        return np.abs(baseline - rf.predict_proba(masked)[:, 1])

    return shift(topk(phi, 3)) - shift(random_cols)


def run_missing_seed(exp: str, seed: int) -> tuple[str, int, float]:
    pair_path = OUT_DIR / f"partials/pairs_{exp}_s{seed}.csv"
    pair_path.parent.mkdir(parents=True, exist_ok=True)
    if pair_path.exists():
        return exp, seed, 0.0

    t0 = time.perf_counter()
    target_bundle = None
    for e, src, tgt, s, bundle, test in iter_all_18_bundles():
        if e == exp and s == seed:
            target_bundle = (bundle, test)
            break
    if target_bundle is None:
        raise RuntimeError(f"Missing bundle {exp} seed={seed}")

    bundle, test = target_bundle
    model = bundle["system"]
    train, fval = bundle["s_train"], bundle["s_fval"]

    g4_all = pd.read_csv(GAP4_ALL_CSV)
    g = g4_all[(g4_all["experiment"] == exp) & (g4_all["seed"] == seed)].copy()
    g["record_index"] = np.arange(len(g))
    g = g.sort_values(["orig_flow_id", "record_index"]).reset_index(drop=True)
    if len(g) != 2400 or not g["perturbation_valid"].all():
        raise ValueError(f"Unexpected Gap 4 rows for {exp} s{seed}: len={len(g)}")

    ids, rev = np.unique(g["orig_flow_id"].to_numpy(), return_inverse=True)
    if len(ids) != 200:
        raise ValueError(f"Expected 200 unique orig_flow_id for {exp} s{seed}, got {len(ids)}")

    explainer = RFShap(model.clf, train.X, max_bg=200, seed=seed, feature_names=FEATURES_6)
    base = test.raw.iloc[ids].reset_index(drop=True)
    noisy = noise_control(base, seed)
    x_tgt = test.X[ids]

    neighbor = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(fval.X)
    match = neighbor.kneighbors(x_tgt, return_distance=False).ravel()
    identity = np.random.default_rng(seed + 20000).choice(len(fval.X), 200, replace=False)

    matrices = [
        fval.X[identity],
        x_tgt,
        model.pre.transform(noisy),
        fval.X[match],
        model.pre.transform(g[FEATURES_6]),
    ]
    all_x = np.vstack(matrices).astype(np.float32)
    unique, inv = np.unique(all_x, axis=0, return_inverse=True)

    phi_chunks = []
    for start in range(0, len(unique), 160):
        phi_chunks.append(explainer.phi(unique[start : start + 160]))
    attrs = np.vstack(phi_chunks)
    phi_splits = np.split(attrs[inv], np.cumsum([len(m) for m in matrices])[:-1])

    raw_dfs = [fval.raw.iloc[identity], base, noisy, fval.raw.iloc[match], g[FEATURES_6]]
    bg_mean = explainer.bg.mean(axis=0)
    rng = np.random.default_rng(seed)
    rand_cols = np.array([rng.choice(6, 3, replace=False) for _ in ids])
    fidelity = [
        gaps_fidelity(model.clf, m, p, bg_mean, rand_cols if i != 4 else rand_cols[rev])
        for i, (m, p) in enumerate(zip(matrices, phi_splits))
    ]
    raw_hash = [np.array([sha_arr(row) for row in df.to_numpy()]) for df in raw_dfs]
    phi_hash = [np.array([sha_arr(row) for row in a]) for a in phi_splits]
    groups = g.drop_duplicates("orig_flow_id")["target_group_hash"].to_numpy()

    batches = []
    for name, j in zip(CONDITIONS, [0, 2, 3, 4]):
        i = 0 if j == 0 else 1
        idx = rev if name == "valid_adversarial" else np.arange(len(ids))
        left, right = phi_splits[i][idx], phi_splits[j]
        jac3, frac3 = overlaps(left, right, 3)
        jac5, frac5 = overlaps(left, right, 5)
        original = identity if i == 0 else ids[idx]
        other = match if j == 3 else original
        batches.append(
            pd.DataFrame(
                dict(
                    experiment=exp,
                    seed=seed,
                    condition=name,
                    orig_flow_id=original,
                    comparison_id=other,
                    reference_partition="source_fval" if i == 0 else "target_test",
                    target_group_hash=groups[idx] if i else "source",
                    record_index=g["record_index"].to_numpy() if j == 4 else -1,
                    clean_input_sha256=raw_hash[i][idx],
                    comparison_input_sha256=raw_hash[j],
                    clean_phi_sha256=phi_hash[i][idx],
                    comparison_phi_sha256=phi_hash[j],
                    stability_cosine=cosine(left, right),
                    stability_spearman=rank_corr(left, right),
                    stability_overlap_k3=jac3,
                    stability_overlap_k5=jac5,
                    intersection_over_k3=frac3,
                    intersection_over_k5=frac5,
                    clean_fidelity_gap=fidelity[i][idx],
                    cond_fidelity_gap=fidelity[j],
                    fidelity_degradation=fidelity[i][idx] - fidelity[j],
                    consistency_cosine=consistency(matrices[j], right, n_neighbors=5),
                    clean_consistency_cosine=consistency(matrices[i], phi_splits[i], n_neighbors=5),
                    exclusion_code="included",
                )
            )
        )

    out_df = pd.concat(batches, ignore_index=True)
    tmp = pair_path.with_suffix(".tmp.csv")
    out_df.to_csv(tmp, index=False)
    tmp.replace(pair_path)
    return exp, seed, time.perf_counter() - t0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    protected_before = snapshot_protected_files()

    tasks = [(exp, seed) for exp in MISSING_EXPS for seed in SEEDS]
    timings = []
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(run_missing_seed, exp, seed): (exp, seed) for exp, seed in tasks}
        for fut in as_completed(futs):
            exp, seed, el = fut.result()
            timings.append({"experiment": exp, "seed": seed, "elapsed_s": round(el, 2)})
            print(f"[Gap5-V6] Done {exp} seed={seed} ({el:.1f}s)", flush=True)

    pd.DataFrame(timings).sort_values(["experiment", "seed"]).to_csv(OUT_DIR / "runtime_missing_12.csv", index=False)

    # Load all pairs (E1, E3 from V3 + E2, E4, E5, E6 from V6)
    v3_files = [ROOT / f"results/v3/gap5/phase2/{e}_s{s}.csv" for e in ("E1", "E3") for s in SEEDS]
    v6_files = [OUT_DIR / f"partials/pairs_{e}_s{s}.csv" for e, s in tasks]
    dfs = [pd.read_csv(p) for p in v3_files + v6_files]
    all_pairs = pd.concat(dfs, ignore_index=True)

    # Summarize 72 run x condition cells
    metrics = [
        "stability_cosine",
        "stability_overlap_k3",
        "stability_overlap_k5",
        "stability_spearman",
        "intersection_over_k3",
        "intersection_over_k5",
        "clean_consistency_cosine",
        "consistency_cosine",
        "clean_fidelity_gap",
        "cond_fidelity_gap",
        "fidelity_degradation",
    ]
    cell_df = all_pairs.groupby(["experiment", "seed", "condition"], as_index=False)[metrics].mean()
    counts = all_pairs.groupby(["experiment", "seed", "condition"], as_index=False).size().rename(columns={"size": "n_pairs"})
    cell_df = cell_df.merge(counts, on=["experiment", "seed", "condition"])
    cell_df.to_csv(OUT_DIR / "cell_summary_all6.csv", index=False)

    # Direction summary (24 direction x condition rows)
    dir_df = cell_df.groupby(["experiment", "condition"], as_index=False)[metrics + ["n_pairs"]].mean()
    dir_df.to_csv(OUT_DIR / "direction_summary_all6.csv", index=False)

    # Paired Wilcoxon across n=6 directions comparing valid_adversarial vs small_noise & cross_benchmark vs small_noise
    piv = dir_df.pivot(index="experiment", columns="condition")
    test_rows = []
    for cond_a, cond_b, metric, alt in [
        ("valid_adversarial", "small_noise", "stability_cosine", "less"),
        ("valid_adversarial", "small_noise", "stability_overlap_k3", "less"),
        ("valid_adversarial", "small_noise", "stability_spearman", "less"),
        ("valid_adversarial", "small_noise", "cond_fidelity_gap", "less"),
        ("cross_benchmark", "small_noise", "stability_cosine", "less"),
        ("cross_benchmark", "small_noise", "stability_overlap_k3", "less"),
        ("cross_benchmark", "small_noise", "stability_spearman", "less"),
    ]:
        a = piv[(metric, cond_a)].to_numpy(dtype=np.float64)
        b = piv[(metric, cond_b)].to_numpy(dtype=np.float64)
        diffs = a - b
        nz = diffs[diffs != 0.0]
        p_raw = float(stats.wilcoxon(nz, alternative=alt, zero_method="wilcox").pvalue) if len(nz) > 0 else 1.0
        test_rows.append(
            {
                "contrast": f"{cond_a}_vs_{cond_b}",
                "metric": metric,
                "alternative": alt,
                "n_directions": len(a),
                "mean_a": float(a.mean()),
                "mean_b": float(b.mean()),
                "mean_diff": float(diffs.mean()),
                "p_raw": p_raw,
            }
        )
    t_df = pd.DataFrame(test_rows)
    t_df["p_holm"] = holm_adjust(t_df["p_raw"].to_numpy(dtype=np.float64))
    t_df.to_csv(OUT_DIR / "h5_tests_all6.csv", index=False)

    assert protected_before == snapshot_protected_files(), "Protected files changed!"
    print(f"[Gap5-V6] Finished all 72 cells ({len(all_pairs)} pairs) in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
