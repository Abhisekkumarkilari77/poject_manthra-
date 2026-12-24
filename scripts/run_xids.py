"""Two-dataset study: train, lock, evaluate.

    python scripts/run_xids.py build --dataset cic|unsw
    python scripts/run_xids.py train --source cic|unsw --seed 11     # reads source train/validation only
    python scripts/run_xids.py lock                                  # hash models and protocol
    python scripts/run_xids.py evaluate --seed 11                    # opens test labels, refuses changed models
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

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

from src.utils.label_vault import SealedLabels, assert_disjoint, write_lock  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import NAMES, features, perturb  # noqa: E402
from src.xids.models import Detector, JointNet, Subset, baseline, metrics  # noqa: E402

torch.set_num_threads(2)
MODELS = data.OUT / "models"
ABLATIONS = {"without_bytes": ["log_fwd_bytes", "log_bwd_bytes", "fwd_mean_size", "bwd_mean_size", "log_byte_rate", "fwd_byte_share"],
             "without_duration": ["log_duration", "log_packet_rate", "log_byte_rate"],
             "without_protocol": ["is_udp"],
             "without_direction": ["fwd_packet_share", "fwd_byte_share", "no_reply"]}


def held_out_auc(make, p, y, fold):
    """Source-only test of unseen attack families and unseen normal time blocks."""
    out = []
    for k in range(3):
        fit, held = fold != k, fold == k
        out.append(roc_auc_score(y[held], make().fit(p[fit], y[fit], fold[fit]).margin(features(p[held]))))
    return out


def train(source, seed):
    cfg = data.config()
    MODELS.mkdir(parents=True, exist_ok=True)
    parts, flows = data.partitions(source, seed), data.flows(source)
    y = np.load(data.POOL / f"{source}_y.npy")
    tr, va = parts["train"], parts["validation"]
    p, yt, yv, xt, xv = flows[tr], y[tr], y[va], features(flows[tr]), features(flows[va])
    ratio = float((yt == 0).sum() / yt.sum())
    log, bundle = [], {}

    def add(name, model, kind, **extra):
        d = Detector(name, model).calibrate(xv, yv, seed)
        score = f1_score(yv, d.predict(xv), average="macro")
        log.append(dict(source=source, seed=seed, model=name, kind=kind, validation_macro_f1=score, **extra))
        return d, score

    for name, settings in cfg["baselines"].items():
        fitted = [(add(name, baseline(name, s, seed, ratio).fit(xt, yt), "baseline", setting=json.dumps(s)), s) for s in settings]
        (bundle[name], _), best = max(fitted, key=lambda v: v[0][1])
        if name == "lightgbm":
            rng = np.random.default_rng(seed)  # defence for trees: add changed copies to training
            strength = cfg["adversarial"]["strengths"]["strong"]
            xa = np.vstack([xt] + [features(perturb(p, strength, rng)) for _ in range(2)])
            bundle["lightgbm_defended"] = add("lightgbm_defended", baseline(name, best, seed, ratio).fit(xa, np.tile(yt, 3)), "defence")[0]
            for label, dropped in ABLATIONS.items():
                columns = [i for i, n in enumerate(NAMES) if n not in dropped]
                model = Subset(baseline(name, best, seed, ratio).fit(xt[:, columns], yt), columns)
                bundle[label] = add(label, model, "feature_ablation")[0]
    fold = data.folds(source, tr)
    for name, weights in cfg["proposed"]["variants"].items():
        make = lambda: JointNet(cfg["proposed"], weights, seed)
        aucs = held_out_auc(make, p, yt, fold)
        start = time.perf_counter()
        model = make().fit(p, yt, fold)
        bundle["net_" + name] = add("net_" + name, model, "proposed", held_out_auc=float(np.mean(aucs)),
                                    fit_seconds=time.perf_counter() - start)[0]
        print(source, seed, name, np.round(aucs, 3), flush=True)
    table = pd.DataFrame(log)
    nets, base = table[table.kind == "proposed"], table[table.kind == "baseline"]
    chosen = dict(proposed=nets.loc[nets.held_out_auc.idxmax(), "model"], baseline=base.loc[base.validation_macro_f1.idxmax(), "model"])
    joblib.dump(bundle, MODELS / f"{source}_{seed}.joblib", compress=3)
    table.to_csv(MODELS / f"{source}_{seed}_selection.csv", index=False)
    (MODELS / f"{source}_{seed}.json").write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    print(source, seed, chosen, flush=True)


def labels(name):
    return SealedLabels(data.POOL / f"{name}_y.npy", name=name)


def lock():
    cfg = data.config()
    outputs = [MODELS / f"{s}_{k}{x}" for s in cfg["datasets"] for k in cfg["seeds"] for x in (".joblib", ".json", "_selection.csv")]
    outputs += [ROOT / "configs/xids.yaml"] + [data.POOL / f"{s}.parquet" for s in cfg["datasets"]]
    write_lock(data.OUT / "lock.json", [labels(s) for s in cfg["datasets"]], [o.relative_to(ROOT) for o in outputs])
    print("locked", len(outputs))


def load(source, seed):
    return joblib.load(MODELS / f"{source}_{seed}.joblib"), json.loads((MODELS / f"{source}_{seed}.json").read_text())


def evaluate(seed):
    cfg, rows, gains = data.config(), [], []
    for exp, (source, target) in cfg["experiments"].items():
        bundle, chosen = load(source, seed)
        test = data.partitions(target, seed)["test"]
        flows = data.flows(target)
        x, y = features(flows[test]), labels(target).open(data.OUT / "lock.json")[test].astype(int)
        group = pd.read_parquet(data.POOL / f"{target}.parquet", columns=["group"]).group.to_numpy()[test]
        if source == target:
            used = data.partitions(source, seed)
            pool = pd.read_parquet(data.POOL / f"{source}.parquet", columns=["group"]).group.to_numpy()
            assert_disjoint({k: pool[v] for k, v in used.items()})
        predicted = {}
        for name, d in bundle.items():
            start = time.perf_counter()
            prob = d.probability(x)
            took = time.perf_counter() - start
            predicted[name] = (prob >= d.threshold).astype(int)
            rows.append(dict(experiment=exp, source=source, target=target, seed=seed, model=name, protocol="source_only",
                             chosen_proposed=name == chosen["proposed"], chosen_baseline=name == chosen["baseline"],
                             **metrics(y, prob, d.threshold), microseconds_per_flow=took / len(x) * 1e6,
                             model_kb=_size(d)))
        if source != target:  # separate track: uses UNLABELLED target flows, so it is not zero-shot
            d = bundle[chosen["proposed"]]
            scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed)
            scaler.fit(features(flows[data.partitions(target, seed)["train"]]))
            rows.append(dict(experiment=exp, source=source, target=target, seed=seed, model=chosen["proposed"],
                             protocol="target_aware_unlabelled", **metrics(y, d.probability(x, scaler), d.threshold)))
        a, b = predicted[chosen["proposed"]], predicted[chosen["baseline"]]
        ids, inverse = np.unique(group, return_inverse=True)
        rng, draws = np.random.default_rng(seed), []
        for _ in range(cfg["bootstrap"]):  # whole signature groups are resampled
            w = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse]
            draws.append(_f1(y, a, w) - _f1(y, b, w))
        one = np.ones(len(y))
        gains.append(dict(experiment=exp, seed=seed, proposed=chosen["proposed"], baseline=chosen["baseline"],
                          macro_f1_gain=_f1(y, a, one) - _f1(y, b, one), ci95_low=np.quantile(draws, .025), ci95_high=np.quantile(draws, .975)))
        np.savez_compressed(data.OUT / f"predictions_{exp}_{seed}.npz", rows=test, y=y, **predicted)
        print(exp, seed, "done", flush=True)
    pd.DataFrame(rows).to_csv(data.OUT / f"evaluation_{seed}.csv", index=False)
    pd.DataFrame(gains).to_csv(data.OUT / f"gains_{seed}.csv", index=False)


def _size(d):
    import io
    buffer = io.BytesIO()
    joblib.dump(d, buffer)
    return buffer.tell() / 1024


def _f1(y, h, w):
    tp, fp, fn, tn = (w[(y == a) & (h == b)].sum() for a, b in ((1, 1), (0, 1), (1, 0), (0, 0)))
    return (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fp + fn, 1)) / 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "train", "lock", "evaluate"])
    parser.add_argument("--dataset")
    parser.add_argument("--source")
    parser.add_argument("--seed", type=int)
    a = parser.parse_args()
    if a.stage == "build":
        print(data.build(a.dataset))
    elif a.stage == "train":
        train(a.source, a.seed)
    elif a.stage == "lock":
        lock()
    else:
        evaluate(a.seed)
