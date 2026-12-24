"""Few-label adaptation experiment for G1 cross-dataset transfer.

    python scripts/run_xids_adapt.py fresh          # find fresh groups, save pool
    python scripts/run_xids_adapt.py run --seed 11  # run both directions for one seed
    python scripts/run_xids_adapt.py lock            # hash results
    python scripts/run_xids_adapt.py evaluate        # aggregate and judge against pass mark
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.utils.label_vault import SealedLabels, file_sha256, write_lock
from src.xids import data
from src.xids.features import features
from src.xids.models import Detector, best_threshold, metrics

torch.set_num_threads(2)

CFG = yaml.safe_load((ROOT / "configs/xids_adapt.yaml").read_text(encoding="utf-8"))
FEWSHOT = data.OUT / "fewshot"
MAIN_LOCK = data.OUT / "lock.json"
SEEDS = data.config()["seeds"]


def _used_groups():
    """All signature groups touched by any seed's train/validation/test/policy partitions."""
    cfg = data.config()
    used = {}
    for name in cfg["datasets"]:
        group = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        seen = set()
        for seed in cfg["seeds"]:
            for part in data.partitions(name, seed).values():
                seen.update(group[part].tolist())
        used[name] = seen
    return used


def fresh():
    """Build fresh-flow pools for each dataset: rows whose group was never used."""
    FEWSHOT.mkdir(parents=True, exist_ok=True)
    used = _used_groups()
    for name in data.config()["datasets"]:
        group = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        y = np.load(data.POOL / f"{name}_y.npy")
        mask = np.array([g not in used[name] for g in group])
        rows = np.flatnonzero(mask)
        n_attack = int(y[rows].sum())
        print(f"{name}: {len(rows)} fresh rows ({n_attack} attacks) from {len(set(group[rows]))} groups")
        np.save(FEWSHOT / f"{name}_fresh_rows.npy", rows)
    print("saved to", FEWSHOT)


def _split_pool_test(rows, group, seed, test_size):
    """Split fresh rows into a labelling pool and a test set, by group."""
    groups = np.unique(group[rows])
    rng = np.random.default_rng([seed, 777])
    rng.shuffle(groups)
    test_groups = set(groups[:len(groups) // 2].tolist())
    test_rows = np.array([r for r in rows if group[r] in test_groups])
    pool_rows = np.array([r for r in rows if group[r] not in test_groups])
    if len(test_rows) > test_size:
        test_rows = np.sort(rng.choice(test_rows, test_size, replace=False))
    return pool_rows, test_rows


def _draw_labels(pool_rows, y, n, rng, balanced=True):
    """Draw n labelled rows from the pool: half attack, half normal if balanced."""
    if not balanced:
        return np.sort(rng.choice(pool_rows, min(n, len(pool_rows)), replace=False))
    attacks = pool_rows[y[pool_rows] == 1]
    normals = pool_rows[y[pool_rows] == 0]
    half = n // 2
    if len(attacks) < half or len(normals) < half:
        return np.sort(rng.choice(pool_rows, min(n, len(pool_rows)), replace=False))
    drawn = np.r_[rng.choice(attacks, half, replace=False), rng.choice(normals, n - half, replace=False)]
    return np.sort(drawn)


def run(seed):
    """Run adaptation for both directions at one seed."""
    cfg_main = data.config()
    FEWSHOT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for exp, (source, target) in cfg_main["experiments"].items():
        if source == target:
            continue
        bundle = joblib.load(data.OUT / "models" / f"{source}_{seed}.joblib")
        chosen = json.loads((data.OUT / "models" / f"{source}_{seed}.json").read_text())
        fresh_rows = np.load(FEWSHOT / f"{target}_fresh_rows.npy")
        group = pd.read_parquet(data.POOL / f"{target}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        y_all = np.load(data.POOL / f"{target}_y.npy")
        flows_all = data.flows(target)
        pool_rows, test_rows = _split_pool_test(fresh_rows, group, seed, CFG["test_flows"])
        x_test = features(flows_all[test_rows])
        y_test = y_all[test_rows]
        source_tr = data.partitions(source, seed)["train"]
        source_va = data.partitions(source, seed)["validation"]
        x_source_tr = features(flows_all[source_tr]) if source == target else features(data.flows(source)[source_tr])
        y_source_tr = np.load(data.POOL / f"{source}_y.npy")[source_tr]
        x_source_va = features(flows_all[source_va]) if source == target else features(data.flows(source)[source_va])
        y_source_va = np.load(data.POOL / f"{source}_y.npy")[source_va]

        for name in [chosen["baseline"], chosen["proposed"]]:
            d = bundle[name]
            prob = d.probability(x_test)
            m = metrics(y_test, prob, d.threshold)
            rows_out.append(dict(experiment=exp, seed=seed, model=name, method="zero_shot",
                                 n_labels=0, draw=0, balanced=True, **m))

        for n_labels in CFG["labelled_flows"]:
            for draw_i in range(CFG["draws"]):
                rng = np.random.default_rng([seed, n_labels, draw_i])
                labelled = _draw_labels(pool_rows, y_all, n_labels, rng, balanced=True)
                x_lab = features(flows_all[labelled])
                y_lab = y_all[labelled]

                # Recalibrate: locked tree detector with probability rescaled on labelled flows
                tree_name = chosen["baseline"]
                d_tree = bundle[tree_name]
                margin = d_tree.margin(x_lab)
                platt = LogisticRegression(C=1e6).fit(margin[:, None], y_lab)
                prob_recal = platt.predict_proba(d_tree.margin(x_test)[:, None])[:, 1]
                thr_recal = best_threshold(y_lab, platt.predict_proba(margin[:, None])[:, 1])
                m = metrics(y_test, prob_recal, thr_recal)
                rows_out.append(dict(experiment=exp, seed=seed, model=tree_name, method="recalibrated",
                                     n_labels=n_labels, draw=draw_i, balanced=True, **m))

                # Target-only: random forest trained on only the labelled flows
                if n_labels >= 10 and len(np.unique(y_lab)) > 1:
                    rf_target = RandomForestClassifier(CFG["trees"], min_samples_leaf=2, class_weight="balanced_subsample",
                                                       n_jobs=2, random_state=seed)
                    rf_target.fit(x_lab, y_lab)
                    prob_tgt = rf_target.predict_proba(x_test)[:, 1]
                    thr_tgt = best_threshold(y_lab, rf_target.predict_proba(x_lab)[:, 1])
                    m = metrics(y_test, prob_tgt, thr_tgt)
                    rows_out.append(dict(experiment=exp, seed=seed, model="target_only_rf", method="target_only",
                                         n_labels=n_labels, draw=draw_i, balanced=True, **m))

                # Adapted: source training + labelled target, repeated to 5000 rows or source size (whichever is smaller)
                target_size = min(5000, len(x_source_tr))
                reps = max(1, target_size // max(len(x_lab), 1))
                x_tgt_rep = np.tile(x_lab, (reps, 1))
                y_tgt_rep = np.tile(y_lab, reps)
                # Subsample source to same size for equal weight
                src_size = min(len(x_source_tr), len(x_tgt_rep))
                src_idx = rng.choice(len(x_source_tr), src_size, replace=False) if src_size < len(x_source_tr) else np.arange(len(x_source_tr))
                x_combined = np.vstack([x_source_tr[src_idx], x_tgt_rep[:src_size]])
                y_combined = np.r_[y_source_tr[src_idx], y_tgt_rep[:src_size]]
                rf_adapt = RandomForestClassifier(CFG["trees"], min_samples_leaf=2, class_weight="balanced_subsample",
                                                   n_jobs=2, random_state=seed)
                rf_adapt.fit(x_combined, y_combined)
                prob_adapt = rf_adapt.predict_proba(x_test)[:, 1]
                x_val_combined = np.vstack([x_source_va, x_lab])
                y_val_combined = np.r_[y_source_va, y_lab]
                thr_adapt = best_threshold(y_val_combined, rf_adapt.predict_proba(x_val_combined)[:, 1])
                m = metrics(y_test, prob_adapt, thr_adapt)
                rows_out.append(dict(experiment=exp, seed=seed, model="adapted_rf", method="adapted",
                                     n_labels=n_labels, draw=draw_i, balanced=True, **m))

                # Random (not balanced) draw at judged_at only
                if n_labels == CFG.get("random_sample_at", 100):
                    lab_rand = _draw_labels(pool_rows, y_all, n_labels, rng, balanced=False)
                    x_rand = features(flows_all[lab_rand])
                    y_rand = y_all[lab_rand]
                    if len(np.unique(y_rand)) > 1:
                        reps_r = max(1, target_size // max(len(x_rand), 1))
                        x_rand_rep = np.tile(x_rand, (reps_r, 1))
                        y_rand_rep = np.tile(y_rand, reps_r)
                        src_r = min(len(x_source_tr), len(x_rand_rep))
                        src_ri = rng.choice(len(x_source_tr), src_r, replace=False) if src_r < len(x_source_tr) else np.arange(len(x_source_tr))
                        rf_rand = RandomForestClassifier(CFG["trees"], min_samples_leaf=2, class_weight="balanced_subsample",
                                                          n_jobs=2, random_state=seed)
                        rf_rand.fit(np.vstack([x_source_tr[src_ri], x_rand_rep[:src_r]]),
                                    np.r_[y_source_tr[src_ri], y_rand_rep[:src_r]])
                        prob_rr = rf_rand.predict_proba(x_test)[:, 1]
                        thr_rr = best_threshold(np.r_[y_source_va, y_rand], rf_rand.predict_proba(np.vstack([x_source_va, x_rand]))[:, 1])
                        m = metrics(y_test, prob_rr, thr_rr)
                        rows_out.append(dict(experiment=exp, seed=seed, model="adapted_rf_random", method="adapted_random",
                                             n_labels=n_labels, draw=draw_i, balanced=False, **m))

            print(f"  {exp} seed={seed} n_labels={n_labels} done", flush=True)

    df = pd.DataFrame(rows_out)
    df.to_csv(FEWSHOT / f"adapt_{seed}.csv", index=False)
    print(f"saved {len(df)} rows to {FEWSHOT / f'adapt_{seed}.csv'}")


def lock_results():
    """Lock the adaptation results."""
    outputs = sorted(FEWSHOT.glob("adapt_*.csv"))
    if not outputs:
        raise FileNotFoundError("No results to lock")
    labels_list = [SealedLabels(data.POOL / f"{n}_y.npy", name=n) for n in data.config()["datasets"]]
    write_lock(FEWSHOT / "lock.json", labels_list, outputs)
    print(f"locked {len(outputs)} files")


def evaluate():
    """Aggregate results and judge against the pass mark."""
    parts = [pd.read_csv(f) for f in sorted(FEWSHOT.glob("adapt_*.csv"))]
    if not parts:
        raise FileNotFoundError("Run the experiment first")
    df = pd.concat(parts, ignore_index=True)

    judged_at = CFG["judged_at"]
    print(f"\n{'='*70}")
    print(f"FEW-LABEL ADAPTATION RESULTS (judged at {judged_at} labels)")
    print(f"{'='*70}\n")

    passed_all = True
    for exp in sorted(df.experiment.unique()):
        print(f"\n--- {exp} ---")
        sub = df[df.experiment == exp]
        zero = sub[sub.method == "zero_shot"]
        for _, row in zero.iterrows():
            print(f"  Zero-shot {row.model}: macro-F1={row.macro_f1:.3f}, recall={row.attack_recall:.3f}, FPR={row.fpr:.3f}")

        for seed in sorted(sub.seed.unique()):
            ss = sub[(sub.seed == seed) & (sub.n_labels == judged_at)]
            for method in ["adapted", "target_only", "recalibrated"]:
                ms = ss[ss.method == method]
                if len(ms):
                    avg = ms.groupby("seed")[["macro_f1", "attack_recall", "fpr"]].mean().iloc[0]
                    print(f"  seed={seed} {method}: mean macro-F1={avg.macro_f1:.3f}, recall={avg.attack_recall:.3f}, FPR={avg.fpr:.3f}")

        # Formal pass/fail at judged_at
        adapted = sub[(sub.method == "adapted") & (sub.n_labels == judged_at)]
        target_only = sub[(sub.method == "target_only") & (sub.n_labels == judged_at)]
        zero_tree = sub[(sub.method == "zero_shot") & (sub.model != sub.model.iloc[0])]  # baseline

        if len(adapted) == 0:
            print("  NO ADAPTED RESULTS")
            passed_all = False
            continue

        for seed in sorted(adapted.seed.unique()):
            a_seed = adapted[adapted.seed == seed]
            t_seed = target_only[target_only.seed == seed]
            z_seed = zero[zero.seed == seed]

            mean_adapt = a_seed.macro_f1.mean()
            mean_tgt = t_seed.macro_f1.mean() if len(t_seed) else 0
            mean_recall = a_seed.attack_recall.mean()
            mean_fpr = a_seed.fpr.mean()

            # Differences
            diff_vs_zero = []
            for _, zr in z_seed.iterrows():
                diff_vs_zero.append(mean_adapt - zr.macro_f1)
            diff_vs_tgt = mean_adapt - mean_tgt

            # 95% CI of adapted macro-F1 draws
            draws_f1 = a_seed.macro_f1.values
            ci_low = np.percentile(draws_f1, 2.5)

            checks = [
                mean_adapt > z_seed.macro_f1.max(),  # beats best zero-shot
                diff_vs_tgt > 0,                      # beats target-only
                ci_low > z_seed.macro_f1.max(),       # 95% CI above zero-shot
                mean_recall >= 0.80,                   # at least 80% attack recall
                mean_fpr <= 0.05,                      # at most 5% FPR
            ]
            check_names = ["beats_zero_shot", "beats_target_only", "ci_above_zero", "recall>=0.80", "fpr<=0.05"]
            ok = all(checks)
            if not ok:
                passed_all = False
            status = "PASS" if ok else "FAIL"
            print(f"  seed={seed}: {status} ({', '.join(n + '=' + str(c) for n, c in zip(check_names, checks))})")

    overall = "PASS" if passed_all else "FAIL"
    print(f"\n{'='*70}")
    print(f"OVERALL: {overall}")
    print(f"{'='*70}")

    # Save summary
    summary = []
    for exp in sorted(df.experiment.unique()):
        sub = df[df.experiment == exp]
        for method in df.method.unique():
            for n in sorted(df.n_labels.unique()):
                ms = sub[(sub.method == method) & (sub.n_labels == n)]
                if len(ms):
                    summary.append(dict(experiment=exp, method=method, n_labels=n,
                                        mean_macro_f1=ms.macro_f1.mean(), std_macro_f1=ms.macro_f1.std(),
                                        mean_recall=ms.attack_recall.mean(), mean_fpr=ms.fpr.mean(),
                                        runs=len(ms)))
    pd.DataFrame(summary).to_csv(FEWSHOT / "summary.csv", index=False)
    return passed_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fresh", "run", "lock", "evaluate"])
    parser.add_argument("--seed", type=int)
    a = parser.parse_args()
    if a.stage == "fresh":
        fresh()
    elif a.stage == "run":
        run(a.seed)
    elif a.stage == "lock":
        lock_results()
    else:
        evaluate()
