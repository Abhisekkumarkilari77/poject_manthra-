"""Few-shot target adaptation for Gap 1. Separate from the zero-shot gate, which it does not change.

For each target, signature groups are split into a label pool and a test half. A fixed budget of
pool flows is labelled. The model and threshold use only those labels (plus source training data),
are written to disk, and only then scored on the test half.
Run one process per target:  python scripts/run_fewshot_gap1.py --target cic
Then combine:                python scripts/run_fewshot_gap1.py --summarize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hybrid.data import PAIRS, split  # noqa: E402
from src.proposed.flows import csv_data  # noqa: E402

CONFIG = ROOT / "configs/fewshot_gap1.yaml"
OUT = ROOT / "results/fewshot_gap1"


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def pool_test_split(groups, seed: int, test_fraction: float, max_test: int):
    """Whole signature groups go to one side. Labels are never consulted."""
    rng = np.random.default_rng(seed)
    keys, inverse = np.unique(groups, return_inverse=True)
    in_test = (rng.random(len(keys)) < test_fraction)[inverse]
    test = np.flatnonzero(in_test)
    if len(test) > max_test:
        test = np.sort(rng.choice(test, max_test, replace=False))
    return np.flatnonzero(~in_test), test


def draw_labels(y, pool, budget: int, sampling: str, seed: int):
    """Choose which pool flows get labelled. 'balanced' assumes the examples can be found."""
    rng = np.random.default_rng([seed, budget])
    if sampling == "random":
        return np.sort(rng.choice(pool, budget, replace=False))
    if sampling != "balanced":
        raise ValueError(f"Unknown sampling: {sampling}")
    parts = [rng.choice(pool[y[pool] == c], budget // 2, replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(parts))


def threshold_at_cap(y, score, cap: float) -> float:
    """Highest-recall threshold with FPR <= cap on the labelled flows."""
    fpr, recall, thresholds = roc_curve(y, score, drop_intermediate=False)
    valid = np.flatnonzero(fpr <= cap)
    return float(thresholds[valid[recall[valid].argmax()]])


def forest(cfg, seed):
    return ExtraTreesClassifier(
        n_estimators=cfg["trees"], min_samples_leaf=cfg["min_samples_leaf"],
        random_state=seed, n_jobs=1,  # parallel vote summation is not bit-reproducible
    )


def balanced_weights(y):
    return len(y) / (2 * np.bincount(y, minlength=2)[y])


def fit_arm(arm, cfg, seed, x_label, y_label, groups_label, source=None, source_model=None):
    """Return (model, out-of-fold scores on the labelled flows). Sees no test data."""
    if arm == "source_only":
        return source_model, source_model.predict_proba(x_label)[:, 1]

    def train(index):
        x, y = x_label[index], y_label[index]
        w = balanced_weights(y)
        if arm == "source_plus_target":
            xs, ys = source
            ws = balanced_weights(ys)
            w = w * ws.sum() / w.sum()  # target labels weigh as much as all source rows together
            x, y, w = np.vstack([xs, x]), np.concatenate([ys, y]), np.concatenate([ws, w])
        return forest(cfg, seed).fit(x, y, sample_weight=w)

    oof = np.zeros(len(y_label))
    folds = StratifiedGroupKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    for fit_index, held_index in folds.split(x_label, y_label, groups_label):
        oof[held_index] = train(fit_index).predict_proba(x_label[held_index])[:, 1]
    return train(np.arange(len(y_label))), oof


def evaluate(y, score, threshold, gate):
    flagged = score >= threshold
    recall, fpr = float(flagged[y == 1].mean()), float(flagged[y == 0].mean())
    balanced = (1 + recall - fpr) / 2
    passed = (balanced >= gate["balanced_accuracy"] and recall >= gate["attack_recall"]
              and fpr <= gate["fpr"] and 0 < flagged.sum() < len(y))
    return dict(balanced_accuracy=balanced, attack_recall=recall, fpr=fpr, gate_pass=bool(passed))


def run_target(target: str):
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    data = csv_data()
    x, _, y, groups, _ = data[target]
    y = y.astype(int)
    directions = {e: s for e, (s, t) in PAIRS.items() if t == target}
    out = OUT / target
    out.mkdir(parents=True, exist_ok=True)
    frozen, rows = [], []
    for seed in cfg["seeds"]:
        pool, test = pool_test_split(groups, seed, cfg["test_fraction"], cfg["max_test_rows"])
        assert not np.intersect1d(groups[pool], groups[test]).size
        sources = {}
        for exp, source_name in directions.items():
            xs, _, ys, gs, _ = data[source_name]
            train = split(gs, seed)[0]
            rng = np.random.default_rng(seed)
            train = rng.choice(train, min(len(train), cfg["max_source_rows"]), replace=False)
            xs, ys = xs[train], ys[train].astype(int)
            model = forest(cfg, seed).fit(xs, ys, sample_weight=balanced_weights(ys))
            sources[exp] = ((xs, ys), model)
        for sampling in cfg["samplings"]:
            for budget in cfg["budgets"]:
                labelled = draw_labels(y, pool, budget, sampling, seed)
                counts = np.bincount(y[labelled], minlength=2)
                evaluable = counts.min() >= cfg["min_class_labels"]
                cache = {}
                for exp, source_name in directions.items():
                    for arm in cfg["arms"]:
                        key = dict(experiment=exp, source=source_name, target=target, seed=seed,
                                   sampling=sampling, budget=budget, arm=arm,
                                   benign_labels=int(counts[0]), attack_labels=int(counts[1]))
                        if not evaluable:
                            rows += [dict(**key, fpr_cap=c, status="INSUFFICIENT_LABELS", gate_pass=False)
                                     for c in cfg["fpr_caps"]]
                            continue
                        # target_only ignores the source, so fit it once per labelled set
                        if arm != "target_only" or arm not in cache:
                            model, oof = fit_arm(arm, cfg, seed, x[labelled], y[labelled],
                                                 groups[labelled], *sources[exp])
                            cuts = {c: threshold_at_cap(y[labelled], oof, c) for c in cfg["fpr_caps"]}
                            result = (model, cuts)
                            if arm == "target_only":
                                cache[arm] = result
                        else:
                            result = cache[arm]
                        model, cuts = result
                        lock = dict(**key, labelled_sha256=digest(labelled), test_sha256=digest(test),
                                    thresholds={str(c): (t if np.isfinite(t) else None) for c, t in cuts.items()})
                        frozen.append(lock)
                        (out / "frozen.json").write_text(json.dumps(frozen, indent=1), encoding="utf-8")
                        score = model.predict_proba(x[test])[:, 1]  # first use of the test rows
                        rows += [dict(**key, fpr_cap=c, status="EVALUATED", **evaluate(y[test], score, t, cfg["gate"]))
                                 for c, t in cuts.items()]
                pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
                print(target, seed, sampling, budget, flush=True)


def summarize():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    frame = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*/results.csv"))], ignore_index=True)
    expected = (len(PAIRS) * len(cfg["seeds"]) * len(cfg["samplings"]) * len(cfg["budgets"])
                * len(cfg["arms"]) * len(cfg["fpr_caps"]))
    keys = ["experiment", "seed", "sampling", "budget", "arm", "fpr_cap"]
    if len(frame) != expected or frame.duplicated(keys).any():
        raise ValueError(f"Incomplete or duplicated grid: {len(frame)} rows, expected {expected}")
    frame.to_csv(OUT / "results.csv", index=False)
    summary = frame.groupby(["sampling", "budget", "arm"]).agg(
        checks=("gate_pass", "size"), passes=("gate_pass", "sum"),
        evaluated=("status", lambda s: int((s == "EVALUATED").sum())),
        mean_balanced_accuracy=("balanced_accuracy", "mean"), min_balanced_accuracy=("balanced_accuracy", "min"),
        mean_attack_recall=("attack_recall", "mean"), mean_fpr=("fpr", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    gate = dict(
        study="few_shot_target_adaptation", uses_target_labels=True,
        changes_zero_shot_gap1=False, zero_shot_gap1_status="FAILED (0/36)",
        all_36_pass=summary[summary.passes == summary.checks][["sampling", "budget", "arm"]].to_dict("records"),
    )
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(frame.groupby(["sampling", "budget", "arm", "experiment"]).gate_pass.sum().unstack().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["cic", "unsw_tgt", "ton"])
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.target:
        run_target(args.target)
    else:
        parser.error("Use --target or --summarize")
