"""G1 method v2 and v3: target-aware few-label adaptation.

    python scripts/run_xids_adapt_v2.py run --seed 11 [--config configs/xids_adapt_v3.yaml]
    python scripts/run_xids_adapt_v2.py evaluate [--config configs/xids_adapt_v3.yaml]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from run_xids_adapt import FEWSHOT, _draw_labels, _split_pool_test  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.models import best_threshold, metrics  # noqa: E402

CONFIG = ROOT / "configs/xids_adapt_v2.yaml"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
OUT = FEWSHOT / "v2"


def use_config(path):
    global CFG, CONFIG, OUT
    CONFIG = Path(path)
    CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    OUT = FEWSHOT / CONFIG.stem.replace("xids_adapt_", "")


def standardise(x, stats):
    mean, spread = stats
    return (x - mean) / spread


def stats_of(x):
    return x.mean(0), np.maximum(x.std(0), 1e-9)


def forest(seed):
    if CFG.get("learner") == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=CFG["trees"], num_leaves=63, class_weight="balanced", n_jobs=2, random_state=seed, verbose=-1)
    return RandomForestClassifier(CFG["trees"], min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=2, random_state=seed)


def keep_features(x_src, y_src, x_lab, y_lab):
    d_src = x_src[y_src == 1].mean(0) - x_src[y_src == 0].mean(0)
    d_lab = x_lab[y_lab == 1].mean(0) - x_lab[y_lab == 0].mean(0)
    keep = np.flatnonzero(np.sign(d_src) == np.sign(d_lab))
    return keep if len(keep) else np.arange(x_src.shape[1])


def fit_adapted(x_src, y_src, x_lab, y_lab, seed, rng):
    idx = rng.choice(len(x_src), min(CFG["source_rows"], len(x_src)), replace=False)
    x = np.vstack([x_src[idx], x_lab])
    y = np.r_[y_src[idx], y_lab]
    w = np.r_[np.ones(len(idx)), np.full(len(y_lab), CFG["target_weight"])]
    return forest(seed).fit(x, y, sample_weight=w)


def fpr_target_threshold(y, oof):
    normal = np.sort(oof[y == 0])[::-1]
    recall = lambda t: (oof[y == 1] >= t).mean()
    fpr = lambda t: (normal >= t).mean()
    cands = np.unique(oof)
    ok = [t for t in cands if fpr(t) <= CFG["max_oof_false_alarm_rate"]]
    return max(ok, key=lambda t: (recall(t), -t)) if ok else float(cands.max())


def out_of_fold_threshold(x_src, y_src, x_lab, y_lab, seed, rng):
    oof = np.zeros(len(y_lab))
    for tr, te in StratifiedKFold(CFG["folds"], shuffle=True, random_state=seed).split(x_lab, y_lab):
        m = fit_adapted(x_src, y_src, x_lab[tr], y_lab[tr], seed, rng)
        oof[te] = m.predict_proba(x_lab[te])[:, 1]
    if CFG.get("threshold_rule") == "fpr_target":
        return fpr_target_threshold(y_lab, oof)
    return best_threshold(y_lab, oof)


def run(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, rows = data.config(), []
    for exp, (source, target) in cfg["experiments"].items():
        if source == target:
            continue
        fresh_rows = np.load(FEWSHOT / f"{target}_fresh_rows.npy")
        group = pd.read_parquet(data.POOL / f"{target}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        y_all = np.load(data.POOL / f"{target}_y.npy")
        flows_all = data.flows(target)
        pool_rows, test_rows = _split_pool_test(fresh_rows, group, seed, CFG["test_flows"])
        x_test, y_test = features(flows_all[test_rows]), y_all[test_rows]
        train = data.partitions(source, seed)["train"]
        x_src = features(data.flows(source)[train])
        y_src = np.load(data.POOL / f"{source}_y.npy")[train]
        if CFG.get("per_dataset_scaling"):
            stats_rng = np.random.default_rng([seed, 9])
            stat_rows = np.sort(stats_rng.choice(pool_rows, min(CFG["target_stats_rows"], len(pool_rows)), replace=False))
            target_stats = stats_of(features(flows_all[stat_rows]))
            x_src = standardise(x_src, stats_of(x_src))
            x_test = standardise(x_test, target_stats)
        else:
            target_stats = None
        n = CFG["judged_at"]
        for draw in range(CFG["draws"]):
            labelled = _draw_labels(pool_rows, y_all, n, np.random.default_rng([seed, n, draw]), balanced=True)
            x_lab, y_lab = features(flows_all[labelled]), y_all[labelled]
            if target_stats is not None:
                x_lab = standardise(x_lab, target_stats)
            keep = np.array(CFG["fixed_features"]) if CFG.get("fixed_features") else keep_features(x_src, y_src, x_lab, y_lab)
            rng = np.random.default_rng([seed, n, draw, 2])
            thr = out_of_fold_threshold(x_src[:, keep], y_src, x_lab[:, keep], y_lab, seed, rng)
            model = fit_adapted(x_src[:, keep], y_src, x_lab[:, keep], y_lab, seed, rng)
            prob = model.predict_proba(x_test[:, keep])[:, 1]
            rows.append(dict(experiment=exp, seed=seed, method="adapted_v2", n_labels=n, draw=draw,
                             n_features=len(keep), threshold=thr, **metrics(y_test, prob, thr)))
            print(f"{exp} seed={seed} draw={draw} done", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"adapt_v2_{seed}.csv", index=False)


def evaluate():
    v2 = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("adapt_v2_*.csv"))], ignore_index=True)
    old = pd.concat([pd.read_csv(f) for f in sorted(FEWSHOT.glob("adapt_*.csv"))], ignore_index=True)
    j, rng, verdicts = CFG["judged_at"], np.random.default_rng(0), []

    def interval(d):
        return np.percentile([rng.choice(d, len(d)).mean() for _ in range(2000)], [2.5, 97.5])

    for exp in sorted(v2.experiment.unique()):
        for seed in sorted(v2.seed.unique()):
            a = v2[(v2.experiment == exp) & (v2.seed == seed)].sort_values("draw")
            t = old[(old.experiment == exp) & (old.seed == seed) & (old.method == "target_only") & (old.n_labels == j)].sort_values("draw")
            zmax = old[(old.experiment == exp) & (old.seed == seed) & (old.method == "zero_shot")].macro_f1.max()
            d_z, d_t = a.macro_f1.values - zmax, a.macro_f1.values - t.macro_f1.values
            checks = dict(beats_zero_shot=a.macro_f1.mean() > zmax, zero_shot_interval_above_0=interval(d_z)[0] > 0,
                          beats_target_only=d_t.mean() > 0, target_only_interval_above_0=interval(d_t)[0] > 0,
                          recall_at_least_80=a.attack_recall.mean() >= 0.80, fpr_at_most_5=a.fpr.mean() <= 0.05)
            verdicts.append(dict(experiment=exp, seed=seed, passed=all(checks.values()), **checks,
                                 macro_f1=a.macro_f1.mean(), target_only=t.macro_f1.mean(), zero_shot=zmax,
                                 recall=a.attack_recall.mean(), fpr=a.fpr.mean(), draws=len(a)))
    df = pd.DataFrame(verdicts)
    df.to_csv(OUT / "verdict.csv", index=False)
    print(df.round(3).to_string(index=False))
    print("OVERALL:", "PASS" if len(df) == 6 and df.passed.all() else "FAIL")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "evaluate"])
    p.add_argument("--seed", type=int)
    p.add_argument("--config", default=str(CONFIG))
    a = p.parse_args()
    use_config(a.config)
    run(a.seed) if a.stage == "run" else evaluate()
