"""Final G5, G9 and G11 study (configs/xids_final.yaml).

    python scripts/run_xids_final.py develop     # train candidates, measure on dev rows only
    python scripts/run_xids_final.py freeze      # select on dev, train all six seeds, set thresholds, hash everything
    python scripts/run_xids_final.py evaluate    # opens the holdout once
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import QuantileTransformer  # noqa: E402

from src.utils.label_vault import SealedLabels, assert_disjoint, write_lock  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.explain import rowwise, shapley  # noqa: E402
from src.xids.features import features, noise, perturb, sensor_error  # noqa: E402
from src.xids.final import (CFG, LOCK, OUT, attack_flows, auroc, dev_labels, error_signals, final_labels, groups, robust_recall,  # noqa: E402
                            rows)
from src.xids.models import Detector, JointNet, Subset, baseline, metrics  # noqa: E402
from src.xids.robust import TunedNet  # noqa: E402

torch.set_num_threads(1)
NET = CFG["network"]
SIGNALS = ["strength", "conflict", "attribution_entropy", "confidence", "entropy", "margin", "novelty", "disagreement"]
RAW = [0, 1, 3, 2, 4, 12]  # duration, forward packets, forward bytes (sender can only raise), then responder values and protocol


def pool(jobs, f, workers=6):
    with ProcessPoolExecutor(workers) as p:
        return list(p.map(f, jobs))


def split(source, seed):
    r, y, flows = rows(source, seed), dev_labels(source), data.flows(source)
    assert_disjoint({k: np.unique(groups(source)[v]) for k, v in r.items()})
    return {k: (flows[r[k]], y[r[k]]) for k in ("train", "validation", "dev")} | {"rows": r}


def make(name, seed, diagnose=False):
    if name == "net_base":
        return JointNet(NET, (0, 0, 0), seed)
    if name == "net_full":
        return JointNet(NET, (1, 1, 0.2), seed)
    options = dict({**CFG["g9"]["candidates"], **CFG["g11"]["candidates"], **CFG["controls"]}[name])
    return TunedNet(NET, options.pop("weights"), seed, diagnose=diagnose, **options)


def detector(name, s, source, seed, diagnose=False):
    (p, y), (pv, yv) = s["train"], s["validation"]
    ratio = float((y == 0).sum() / y.sum())
    if name in CFG["baselines"]:
        model = baseline(name, CFG["baselines"][name], seed, ratio).fit(features(p), y)
    elif name == "monotone_lgbm":
        from lightgbm import LGBMClassifier
        m = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, class_weight="balanced", n_jobs=1, random_state=seed, verbose=-1,
                           monotone_constraints=[1, 1, 1, 0, 0, 0])
        model = Subset(m.fit(features(p)[:, RAW], y), RAW)
    else:
        model = make(name, seed, diagnose).fit(p, y, data.folds(source, s["rows"]["train"]))
    return Detector(name, model).calibrate(features(pv), yv, seed)


def develop_one(job):
    source, seed, name = job
    torch.set_num_threads(1)
    s, start = split(source, seed), time.perf_counter()
    d = detector(name, s, source, seed, diagnose=True)
    took = time.perf_counter() - start
    p, y = s["dev"]
    m = metrics(y, d.probability(features(p)), d.threshold)
    before, after = robust_recall(d, attack_flows(source, s["rows"]["dev"], dev_labels(source), seed), seed)
    out = dict(source=source, seed=seed, model=name, fit_seconds=took, **m, recall_before=before,
               recall_after=min(after["score", 200], after["decision", 200]))
    if name in CFG["g11"]["candidates"] or name in ("net_base", "net_full"):
        pt, yt = s["train"]
        fold, scores = data.folds(source, s["rows"]["train"]), []
        for k in range(3):
            f = fold != k
            scores.append(roc_auc_score(yt[~f], make(name, seed).fit(pt[f], yt[f], fold[f]).margin(features(pt[~f]))))
        out["held_out_auc"] = float(np.mean(scores))
    history = [dict(source=source, seed=seed, model=name, **h) for h in getattr(d.model, "history", [])]
    print(out, flush=True)
    return out, history


def develop():
    OUT.mkdir(exist_ok=True)
    names = ["net_base", "net_full", "lightgbm", "monotone_lgbm", *CFG["g9"]["candidates"], *CFG["g11"]["candidates"]]
    done = pool([(s, k, n) for n in names for k in CFG["seeds"]["approved"] for s in CFG["datasets"]], develop_one)
    pd.DataFrame([d[0] for d in done]).to_csv(OUT / "dev_candidates.csv", index=False)
    pd.DataFrame([h for d in done for h in d[1]]).to_csv(OUT / "dev_training_history.csv", index=False)
    print(json.dumps(select(), indent=1))


def select():
    t = pd.read_csv(OUT / "dev_candidates.csv").groupby(["model", "source"])[["macro_f1", "recall_after", "held_out_auc"]].mean().unstack()
    drop9 = (t.macro_f1.loc["net_full"] - t.macro_f1).max(axis=1)
    g9 = [n for n in CFG["g9"]["candidates"] if drop9[n] <= 0.01] or ["net_full"]
    drop11 = (t.macro_f1.loc["net_base"] - t.macro_f1).max(axis=1)
    names = list(CFG["g11"]["candidates"])
    ok = [n for n in names if drop11[n] <= 0.005]
    auc = t.held_out_auc.mean(axis=1)
    return dict(g9=t.recall_after.min(axis=1).loc[g9].idxmax(), g9_eligible=g9, g11=auc.loc[ok].idxmax() if ok else drop11.loc[names].idxmin(),
                g11_eligible=ok)


def signals(bundle, name, source_train, x, seed):
    rng = np.random.default_rng([seed, 3])
    ref = features(source_train[rng.choice(len(source_train), 5000, replace=False)])
    scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed).fit(ref)
    near = NearestNeighbors(n_neighbors=5).fit(np.clip(scaler.transform(ref), -5, 5))
    novelty = lambda v: near.kneighbors(np.clip(scaler.transform(v), -5, 5))[0].mean(1)
    committee = [bundle[n] for n in ("xgboost", "logistic_regression")]
    return error_signals(bundle[name], committee, ref[:200], novelty, x, seed)


def g5_table(bundle, name, train, p, y, seed):
    """Signals for all wrong decisions (up to a cap) and a sample of correct ones; weight restores the natural rate."""
    x = features(p)
    wrong = bundle[name].predict(x) != y
    rng, c = np.random.default_rng([seed, 4]), CFG["g5"]["sample"]
    w, r = (np.flatnonzero(v) for v in (wrong, ~wrong))
    pw, pr = rng.choice(w, min(len(w), c["wrong"]), replace=False), rng.choice(r, min(len(r), c["correct"]), replace=False)
    pick = np.r_[pw, pr]
    t = signals(bundle, name, train, x[pick], seed)
    return t.assign(wrong=wrong[pick].astype(int), weight=np.r_[np.full(len(pw), len(w) / max(len(pw), 1)), np.full(len(pr), len(r) / len(pr))])


def freeze_one(job):
    source, seed, chosen = job
    torch.set_num_threads(1)
    s = split(source, seed)
    names = dict.fromkeys(["net_base", "net_full", "lightgbm", "xgboost", "logistic_regression", "monotone_lgbm", chosen["g9"], chosen["g11"],
                           *CFG["g11"]["candidates"], *CFG["controls"]])
    bundle, took = {}, {}
    for n in names:
        start = time.perf_counter()
        bundle[n] = detector(n, s, source, seed)
        took[n] = time.perf_counter() - start
    joblib.dump(bundle, OUT / f"models_{source}_{seed}.joblib", compress=3)
    p, y = s["dev"]
    parts = [g5_table(bundle, n, s["train"][0], p, y, seed).assign(source=source, seed=seed, detector=n) for n in CFG["g5"]["detectors"]]
    print("frozen", source, seed, flush=True)
    return pd.concat(parts), [dict(source=source, seed=seed, model=k, fit_seconds=v) for k, v in took.items()]


def freeze():
    chosen = select()
    seeds = CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]
    done = pool([(s, k, chosen) for k in seeds for s in CFG["datasets"]], freeze_one)
    dev = pd.concat([d[0] for d in done])
    dev.to_parquet(OUT / "g5_dev_signals.parquet", index=False)
    pd.DataFrame([r for d in done for r in d[1]]).to_csv(OUT / "fit_seconds.csv", index=False)
    rule = {}
    for (source, name), t in dev.groupby(["source", "detector"]):
        a = t[t.seed.isin(CFG["seeds"]["approved"])]
        for sig in SIGNALS:
            sign = 1 if np.mean([auroc(g.wrong, g[sig]) for _, g in a.groupby("seed")]) >= 0.5 else -1
            for seed, g in t.groupby("seed"):
                good = sign * g[sig][g.wrong == 0]
                rule[f"{source}|{name}|{sig}|{seed}"] = dict(sign=sign, threshold=float(np.quantile(good, 1 - CFG["g5"]["dev_false_flag_target"])))
    (OUT / "frozen.json").write_text(json.dumps(dict(selected=chosen, g5=rule), indent=1), encoding="utf-8")
    files = [OUT / f"models_{s}_{k}.joblib" for s in CFG["datasets"] for k in seeds] + [
        OUT / n for n in ("frozen.json", "dev_candidates.csv", "g5_dev_signals.parquet")] + [data.POOL / f"{n}.parquet" for n in CFG["datasets"]]
    code = ["configs/xids_final.yaml", "src/xids/final.py", "src/xids/robust.py", "src/xids/features.py", "src/xids/models.py"]
    write_lock(LOCK, [SealedLabels(data.POOL / f"{n}_y.npy", name=n) for n in CFG["datasets"]], [f.relative_to(ROOT) for f in files] + code)
    print("locked", len(files) + len(code), chosen)


def weighted_f1(y, h, w):
    tp, fp, fn, tn = (np.bincount(((y == a) & (h == b)).astype(int), w, 2)[1] for a, b in ((1, 1), (0, 1), (1, 0), (0, 0)))
    return (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fp + fn, 1)) / 2


def evaluate_one(job):
    exp, source, target, seed = job
    torch.set_num_threads(1)
    frozen = json.loads((OUT / "frozen.json").read_text())
    chosen, bundle = frozen["selected"], joblib.load(OUT / f"models_{source}_{seed}.joblib")
    r, ys = rows(target, seed)["final"], final_labels(target)
    p, y = data.flows(target)[r], ys[r]
    x, common = features(p), dict(experiment=exp, seed=seed)
    predicted, clean, robust, g5, pairs, extra = {}, [], [], [], [], []
    for name, d in bundle.items():
        start = time.perf_counter()
        prob = d.probability(x)
        took = time.perf_counter() - start
        predicted[name] = (prob >= d.threshold).astype(int)
        moved = d.predict(features(sensor_error(p, 0.05, 0.05, np.random.default_rng([seed, 7]))))
        clean.append(dict(**common, model=name, **metrics(y, prob, d.threshold), changed_by_sensor_error=float((moved != predicted[name]).mean()),
                          microseconds_per_flow=1e6 * took / len(x)))
    ids, inverse = np.unique(groups(target)[r], return_inverse=True)
    rng = np.random.default_rng([seed, 11])
    draw = [np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse].astype(float) for _ in range(CFG["bootstrap"])]
    compare = [(n, "net_base") for n in dict.fromkeys(["net_full", chosen["g11"], *CFG["g11"]["candidates"]])] + [
        (chosen["g9"], "net_full"), ("net_full", "lightgbm"), (chosen["g11"], "lightgbm"),
        (chosen["g11"], "net_base_long"), (chosen["g9"], "net_full_long"), ("net_base_long", "net_base")]
    one = np.ones(len(y))
    for a, b in dict.fromkeys(compare):
        gap = [weighted_f1(y, predicted[a], w) - weighted_f1(y, predicted[b], w) for w in draw]
        pairs.append(dict(**common, model=a, reference=b, difference=weighted_f1(y, predicted[a], one) - weighted_f1(y, predicted[b], one),
                          ci_low=np.quantile(gap, .025), ci_high=np.quantile(gap, .975)))
    q = attack_flows(target, r, ys, seed)
    for name in dict.fromkeys(["net_base", "net_full", chosen["g9"], chosen["g11"], *CFG["controls"], "lightgbm", "monotone_lgbm"]):
        for strength in CFG["g9"]["strengths_reported"]:
            before, after = robust_recall(bundle[name], q, seed, strength)
            robust += [dict(**common, model=name, strength=strength, attack=k, queries=n, recall_before=before, recall_after=v) for (k, n), v in after.items()]
    train = data.flows(source)[rows(source, seed)["train"]]
    for name in CFG["g5"]["detectors"]:
        t = g5_table(bundle, name, train, p, y, seed)
        for sig in SIGNALS:
            rule = frozen["g5"][f"{source}|{name}|{sig}|{seed}"]
            v, wrong = rule["sign"] * t[sig], t.wrong == 1
            flag = v > rule["threshold"]
            precision, recall, _ = precision_recall_curve(t.wrong, v, sample_weight=t.weight)
            g5.append(dict(**common, detector=name, signal=sig, sign=rule["sign"], error_rate=float((t.weight * wrong).sum() / t.weight.sum()), wrong=int(wrong.sum()),
                           auroc=auroc(t.wrong, v), pr_auc=float(-np.trapezoid(precision, recall)), flagged_wrong=float(flag[wrong].mean()),
                           flagged_correct=float(flag[~wrong].mean())))
        extra.append(t.assign(**common, detector=name))
        z = x[np.random.default_rng([seed, 6]).choice(len(x), 300, replace=False)]
        start = time.perf_counter()
        shapley(bundle[name].margin, z, x[:200], CFG["g5"]["permutations"], seed)
        clean[[c["model"] for c in clean].index(name)]["explain_microseconds_per_flow"] = 1e6 * (time.perf_counter() - start) / 300
    print("evaluated", exp, seed, flush=True)
    return clean, pairs, robust, g5, pd.concat(extra)


def evaluate():
    if (OUT / "final_clean.csv").exists():
        raise SystemExit("The holdout was already opened. A second opening would not be confirmatory.")
    seeds = CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]
    done = pool([(e, *v, k) for k in seeds for e, v in CFG["experiments"].items()], evaluate_one)
    for i, name in enumerate(("clean", "pairs", "robust", "g5")):
        pd.DataFrame([r for d in done for r in d[i]]).to_csv(OUT / f"final_{name}.csv", index=False)
    pd.concat([d[4] for d in done]).to_parquet(OUT / "g5_final_signals.parquet", index=False)


if __name__ == "__main__":
    {"develop": develop, "freeze": freeze, "evaluate": evaluate}[sys.argv[1]]()
