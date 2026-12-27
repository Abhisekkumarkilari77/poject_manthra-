"""Arm A4: a regularized correction of the source score, fitted on released target labels.

Run because the protocol's condition held (best-threshold recall below 0.80 in some A0-A3 run).
Its form was written after A0-A3 were seen; see config/a4.json.
"""
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import engine
import run

SPEC = json.loads((run.HERE / "config/a4.json").read_text(encoding="utf-8"))


class Correction:
    classes_ = np.array([0, 1])

    def __init__(self, source_model, mean, spread):
        self.source, self.mean, self.spread = source_model, mean, spread

    def design(self, x):
        p = np.clip(engine.alarm_score(self.source, x), 1e-4, 1 - 1e-4)
        return np.c_[np.log(p / (1 - p)), (x - self.mean) / self.spread]

    def fit(self, x, y):
        self.line = LogisticRegression(C=SPEC["C"], class_weight="balanced", max_iter=2000).fit(self.design(x), y)
        return self

    def predict_proba(self, x):
        return self.line.predict_proba(self.design(x))


def one(run_id):
    if run.done("g1", SPEC["arm"], run_id):
        return
    pair, seed = run_id.split(":")
    source, target = pair.split(">")
    seed = int(seed)
    t = run.target_table(target, seed)
    (xs, ys), valid, _ = run.source_rows(source, seed)
    cfg = run.settings(run.CFG["model"]["g1"]["trees"])
    model, cut = zero = run.fit_zero(xs, ys, valid, seed, cfg["trees"], cfg["rate"], 2)
    mean, spread = xs.mean(axis=0), np.maximum(xs.std(axis=0), 0.1)

    def fitter(x, y, xs_, ys_, seed_, trees, rate, jobs=2, cautious=None):
        if np.bincount(y, minlength=2).min() < SPEC["min_per_class"] or (y == 0).sum() < 20:
            return None
        oof = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed_).split(x, y):
            oof[b] = Correction(model, mean, spread).fit(x[a], y[a]).predict_proba(x[b])[:, 1]
        threshold = engine.cautious_cut(oof[y == 0], cautious)
        return None if threshold is None else (Correction(model, mean, spread).fit(x, y), threshold)

    engine.fit_pooled = fitter
    queries = {int(k): v for k, v in run.CFG["g1_arms"]["A2_10x50"]["queries"].items()}
    out = run.replay(t, (xs, ys), queries, seed, cautious=SPEC["cautious"], zero=zero, **cfg)
    last = out["last"][0]
    y = t["y"][out["ids"]]
    score = engine.alarm_score(last, t["x"][out["ids"]])
    run.save("g1", SPEC["arm"], run_id, t, out,
             dict(ceiling_final_model=run.ceiling(y, score), auc_final_model=float(run.roc_auc_score(y, score))))
    print("a4", run_id, "done", flush=True)


if __name__ == "__main__":
    import a4
    Parallel(n_jobs=1)(delayed(a4.one)(i) for i in run.IDS)
