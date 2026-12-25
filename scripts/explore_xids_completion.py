"""Development only: tries methods for G1, G2, G8 and G11 on OPEN groups. Holdout labels stay masked (final.dev_labels).

    python scripts/explore_xids_completion.py g1|g2|g8|g11|g11t|g11l
"""
from __future__ import annotations

import sys

from run_xids_final import CFG, NET, OUT, Detector, TunedNet, baseline, data, dev_labels, features, groups, joblib, metrics, np, pd, pool, rows, split, torch

from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.xids.final import is_holdout
from src.xids.risk import RiskModel, aurc, fit_fusion

DEV = data.OUT / "completion" / "dev"
CROSS = {"E03": ("cic", "unsw"), "E04": ("unsw", "cic")}
G11 = {"rob03": [1, 0, .3, 0], "rob1": [1, 0, 1, 0], "rob01": [1, 0, .1, 0], "exp005": [1, 0, 0, .05], "exp02": [1, 0, 0, .2],
       "rob03_exp005": [1, 0, .3, .05], "gen1": [1, 1, 0, 0], "gen4_rob03": [1, 4, .3, 0]}


def spare(name, seed, n, skip):
    """Open rows whose groups are in none of the given rows."""
    g = groups(name)
    ok = np.flatnonzero(~is_holdout(name) & ~np.isin(g, np.unique(g[skip])))
    return np.sort(np.random.default_rng([seed, 21]).choice(ok, n, replace=False))


def g11(job):
    source, seed, name = job
    torch.set_num_threads(1)
    s = split(source, seed)
    if name == "net_base":
        d = joblib.load(OUT / f"models_{source}_{seed}.joblib")["net_base"]
    else:
        m = TunedNet(NET, G11[name], seed).fit(*s["train"], data.folds(source, s["rows"]["train"]))
        d = Detector(name, m).calibrate(features(s["validation"][0]), s["validation"][1], seed)
    out = []
    for target in CFG["datasets"]:
        r = rows(target, seed)["dev"]
        out.append(dict(model=name, seed=seed, source=source, target=target, **metrics(dev_labels(target)[r], d.probability(features(data.flows(target)[r])), d.threshold)))
    return out


JOINT = {"pooled": [1, 0, 0, 0], "joint_gen": [1, 1, 0, 0], "joint_gen_rob": [1, 1, .1, 0]}
LONG = {"pooled_r2": ([1, 0, 0, 0], 2), "pooled_r4": ([1, 0, 0, 0], 4), "gen03_r2": ([1, .3, 0, 0], 2), "gen03_r4": ([1, .3, 0, 0], 4)}  # 30 epochs, control net_base_long


def fit_joint(weights, s, env, p, yl, seed, repeat=16, epochs=None, folds=5):
    """One network for both sites: source rows plus repeated labelled target rows, which form their own environment."""
    fit = lambda i: TunedNet(NET, weights, seed, epochs=epochs).fit(np.r_[s["train"][0], np.repeat(p[i], repeat, 0)], np.r_[s["train"][1], np.repeat(yl[i], repeat)],
                                                     np.r_[env, np.full(len(i) * repeat, 3)])
    d = Detector("joint", fit(np.arange(len(yl)))).calibrate(features(s["validation"][0]), s["validation"][1], seed)
    oof = np.zeros(len(yl))
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed).split(p, yl):
        oof[b] = fit(a).margin(features(p[b]))
    return d, float(np.quantile(oof[yl == 0], .96)) + 1e-9


def g11t(job):
    source, seed, name = job
    torch.set_num_threads(1)
    target = {"cic": "unsw", "unsw": "cic"}[source]
    s, y, flows = split(source, seed), dev_labels(target), data.flows(target)
    test = rows(target, seed)["dev"]
    pool_rows, rng = spare(target, seed, 200000, test), np.random.default_rng([seed, 500, 0])
    lab = np.r_[rng.choice(pool_rows[y[pool_rows] == 1], 250, replace=False), rng.choice(pool_rows[y[pool_rows] == 0], 250, replace=False)]
    env, bundle = data.folds(source, s["rows"]["train"]), joblib.load(OUT / f"models_{source}_{seed}.joblib")
    long = name in LONG
    d, cut = fit_joint(LONG[name][0], s, env, flows[lab], y[lab], seed, LONG[name][1], 30, 3) if long else fit_joint(JOINT[name], s, env, flows[lab], y[lab], seed)
    base, short = bundle["net_base_long" if long else "net_base"], bundle["net_base"]
    out = []
    for n, (p, t) in {source: s["dev"], target: (flows[test], y[test])}.items():
        x = features(p)
        got = metrics(t, d.probability(x), d.threshold) if n == source else metrics(t, d.margin(x), cut)
        out.append(dict(model=name, seed=seed, source=source, target=n, gain=got["macro_f1"] - metrics(t, base.probability(x), base.threshold)["macro_f1"], gain_short=got["macro_f1"] - metrics(t, short.probability(x), short.threshold)["macro_f1"], **got))
    return out


g11l = g11t


def few_label(x, y, xt, seed, xs=None, ys=None, prior=None, prior_t=None, rate=0.04, learner="rf"):
    """Fit on labelled target flows (plus source rows or a source score) with a threshold from out-of-fold normal scores."""
    def fit(i):
        a, b, w = x[i], y[i], np.full(len(i), 1.0)
        if prior is not None:
            a = np.c_[a, prior[i]]
        if xs is not None:
            a, b, w = np.r_[a, xs], np.r_[b, ys], np.r_[w * 5 * len(xs) / len(i) / 5, np.full(len(xs), .2)]
        m = (RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed) if learner == "rf" else
             LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=5, learning_rate=.1, n_jobs=1, verbose=-1, random_state=seed))
        return m.fit(a, b, sample_weight=w)
    full = lambda v, p: v if prior is None else np.c_[v, p]
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        oof[b] = fit(a).predict_proba(full(x[b], None if prior is None else prior[b]))[:, 1]
    return fit(np.arange(len(y))).predict_proba(full(xt, prior_t))[:, 1], float(np.quantile(oof[y == 0], 1 - rate)) + 1e-9


def g1(job):
    exp, seed, n = job
    source, target = CROSS[exp]
    y, flows = dev_labels(target), data.flows(target)
    test = rows(target, seed)["dev"]
    pool_rows = spare(target, seed, 200000, test)
    xt, yt, s = features(flows[test]), y[test], split(source, seed)["train"]
    bundle = joblib.load(OUT / f"models_{source}_{seed}.joblib")
    out = []
    for draw in range(3):
        rng = np.random.default_rng([seed, n, draw])
        lab = np.r_[rng.choice(pool_rows[y[pool_rows] == 1], n // 2, replace=False), rng.choice(pool_rows[y[pool_rows] == 0], n - n // 2, replace=False)]
        x, yl = features(flows[lab]), y[lab]
        pick = rng.choice(len(s[1]), 5000, replace=False)
        xs, ys = features(s[0][pick]), s[1][pick]
        net = lambda v: np.c_[bundle["net_full"].margin(v), bundle["lightgbm"].margin(v)]
        for name, kw in dict(target_rf={}, target_lgbm=dict(learner="lgbm"), pooled_rf=dict(xs=xs, ys=ys),
                             score_rf=dict(prior=net(x), prior_t=net(xt))).items():
            p, t = few_label(x, yl, xt, seed, **kw)
            out.append(dict(experiment=exp, seed=seed, n=n, draw=draw, method=name, **metrics(yt, p, t)))
    return out


def g8(job):
    exp, seed = job
    source, target = CROSS[exp]
    y, flows, s = dev_labels(target), data.flows(target), split(source, seed)
    test = rows(target, seed)["dev"]
    pool_rows = spare(target, seed, 200000, test)
    (p, ys), (pv, yv) = s["train"], s["validation"]
    x, xv, xt, yt = features(p), features(pv), features(flows[test]), y[test]
    auc = lambda a, b: np.array([roc_auc_score(b, c) - .5 for c in a.T])
    src, out = auc(x, ys), []

    def score(cols, name, n, draw):
        m = RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=seed).fit(x[:, cols], ys)
        from src.xids.models import Subset
        d = Detector(name, Subset(m, cols)).calibrate(xv, yv, seed)
        out.append(dict(experiment=exp, seed=seed, method=name, n=n, draw=draw, cols=str(list(map(int, cols))), **metrics(yt, d.probability(xt), d.threshold)))
    score(list(range(13)), "all", 0, 0)
    for n in (100, 500):
        for draw in range(2):
            rng = np.random.default_rng([seed, n, draw])
            lab = np.r_[rng.choice(pool_rows[y[pool_rows] == 1], n // 2, replace=False), rng.choice(pool_rows[y[pool_rows] == 0], n // 2, replace=False)]
            a = auc(features(flows[lab]), y[lab])
            agree = np.where(np.sign(a) == np.sign(src), np.minimum(np.abs(a), np.abs(src)), 0)
            order = np.argsort(-agree)
            for k in (1, 2, 3):
                score(np.sort(order[:k]), f"top{k}", n, draw)
            score(np.flatnonzero(agree >= .1), "agree10", n, draw)
    return out


def g2(job):
    source, seed = job
    torch.set_num_threads(1)
    bundle, s, out = joblib.load(OUT / f"models_{source}_{seed}.joblib"), split(source, seed), []
    x = features(s["train"][0])
    ref = x[np.random.default_rng(seed).choice(len(x), 5000, replace=False)]
    ys, fs = dev_labels(source), data.flows(source)
    fit = spare(source, seed, 60000, np.r_[s["rows"]["train"], s["rows"]["validation"], s["rows"]["dev"]])
    for name in ("lightgbm", "net_full"):
        r = RiskModel(bundle[name], [bundle[n] for n in ("xgboost", "logistic_regression")], ref, 5, seed)
        r.anchor(features(s["validation"][0]))
        xf = features(fs[fit])
        sf, wf = r.signals(xf), (bundle[name].predict(xf) != ys[fit]).astype(int)
        single = int(np.argmin([aurc(v, wf) for v in sf.T]))
        w = fit_fusion(sf, wf)
        design = lambda v, q: np.c_[v, bundle[name].margin(q), v[:, 0] * v[:, 2]]
        mono = [1, 1, 1, 0, 0]
        gbm = LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=.05, min_child_samples=50, monotone_constraints=mono, n_jobs=1, verbose=-1, random_state=seed).fit(design(sf, xf), wf)
        for target in CFG["datasets"]:
            t = rows(target, seed)["dev"]
            xt = features(data.flows(target)[t])
            st, wt = r.signals(xt), (bundle[name].predict(xt) != dev_labels(target)[t]).astype(int)
            res = dict(uncertainty=aurc(st[:, 0], wt), novelty=aurc(st[:, 1], wt), disagreement=aurc(st[:, 2], wt), linear=aurc(st @ w, wt),
                       equal=aurc(st.mean(1), wt), no_novelty=aurc(st[:, [0, 2]].mean(1), wt), product=aurc(st[:, 0] * st[:, 2], wt), gbm=aurc(gbm.predict_proba(design(st, xt))[:, 1], wt))
            out.append(dict(source=source, target=target, seed=seed, detector=name, single=["uncertainty", "novelty", "disagreement"][single], reference=[res[k] for k in ("uncertainty", "novelty", "disagreement")][single],
                            novel=r.novel_share(st, .95), weights=str(w.round(2)), **res))
    return out


if __name__ == "__main__":
    DEV.mkdir(parents=True, exist_ok=True)
    seeds, stage = CFG["seeds"]["approved"], sys.argv[1]
    jobs = dict(g11l=[(s, k, n) for n in LONG for k in seeds for s in CFG["datasets"]], g11t=[(s, k, n) for n in JOINT for k in seeds for s in CFG["datasets"]], g11=[(s, k, n) for n in ("net_base", *G11) for k in seeds for s in CFG["datasets"]], g1=[(e, k, n) for n in (2000, 1000, 500, 200) for e in CROSS for k in seeds],
                g8=[(e, k) for e in CROSS for k in seeds], g2=[(s, k) for s in CFG["datasets"] for k in seeds])[stage]
    done = pool(jobs, globals()[stage], int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    d = pd.DataFrame([r for part in done for r in part])
    d.to_csv(DEV / f"{stage}.csv", index=False)
    pd.set_option("display.width", 230)
    if stage == "g2":
        print(d.drop(columns=["seed"]).round(4).to_string())
    else:
        print(d.groupby([c for c in ("experiment", "source", "target", "n", "model", "method") if c in d])[[c for c in ("gain", "gain_short", "macro_f1", "attack_recall", "fpr") if c in d]].agg(["mean", "min", "max"]).round(3).to_string())
        if stage == "g8":
            print(d.groupby(["experiment", "method"]).cols.agg(lambda c: c.value_counts().to_dict()).to_string())
