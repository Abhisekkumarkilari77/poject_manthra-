"""Completion study (configs/xids_completion.yaml): revised claims for G1, G2, G5, G6, G8, G10 and G11.

    python scripts/run_xids_completion.py predict g5|g2|g8|g1|g11|g10|g6   # no reserve label is read
    python scripts/run_xids_completion.py lock                             # hash every prediction
    python scripts/run_xids_completion.py evaluate                         # opens the reserve labels once
"""
from __future__ import annotations

import json
import sys
import time

import yaml
from explore_xids_completion import few_label, fit_joint, spare
from lightgbm import LGBMClassifier
from run_xids_final import (CFG, NET, OUT, ROOT, Detector, SealedLabels, Subset, assert_disjoint, auroc, baseline, data, dev_labels, features, groups,
                            joblib, metrics, np, pd, pool, rows, split, torch, write_lock)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src.xids.drift import Adwin, input_change
from src.xids.explain import shapley
from src.xids.final import is_holdout
from src.xids.models import JointNet
from src.xids.risk import RiskModel, aurc

C = yaml.safe_load((ROOT / "configs/xids_completion.yaml").read_text(encoding="utf-8"))
HERE = data.OUT / "completion"
PRED, LOCK = HERE / "predictions", HERE / "lock.json"
CROSS = {"E03": ("cic", "unsw"), "E04": ("unsw", "cic")}
ALL = {k: tuple(v) for k, v in CFG["experiments"].items()}
DETECTORS = ("lightgbm", "net_full")
_reserve: dict = {}


def reserve(name):
    """Holdout rows whose group has no row scored in the final study."""
    if name not in _reserve:
        g = groups(name)
        used = np.unique(np.concatenate([g[rows(name, s)["final"]] for s in CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]]))
        _reserve[name] = np.flatnonzero(is_holdout(name) & ~np.isin(g, used))
    return _reserve[name]


def test_rows(name, seed):
    return np.sort(np.random.default_rng([seed, 31]).choice(reserve(name), C["test_flows"], replace=False))


def load(source, seed):
    return joblib.load(OUT / f"models_{source}_{seed}.joblib")


def balanced(target, seed, n, draw):
    """Labelled target flows from open groups. Masked labels cannot be drawn."""
    y, r = dev_labels(target), spare(target, seed, 200000, rows(target, seed)["dev"])
    rng = np.random.default_rng([seed, n, draw, 7])
    pick = np.r_[rng.choice(r[y[r] == 1], n // 2, replace=False), rng.choice(r[y[r] == 0], n - n // 2, replace=False)]
    return pick, y[pick]


def save(gap, tag, meta, arrays):
    PRED.mkdir(parents=True, exist_ok=True)
    path = PRED / f"{gap}_{tag}"
    if path.with_suffix(".npz").exists():
        raise SystemExit(f"{path.name} exists")
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("saved", gap, tag, flush=True)


def g5(job):
    exp, seed = job
    source, target = ALL[exp]
    b, r = load(source, seed), test_rows(target, seed)
    x, out = features(data.flows(target)[r]), dict(rows=r)
    for n in DETECTORS:
        p = b[n].probability(x)
        q = np.clip(p, 1e-12, 1 - 1e-12)
        out |= {f"{n}_pred": p >= b[n].threshold, f"{n}_entropy": -(q * np.log(q) + (1 - q) * np.log(1 - q))}
    save("g5", f"{exp}_{seed}", dict(target=target), out)


def risk_model(b, name, s, seed):
    x = features(s["train"][0])
    ref = x[np.random.default_rng(seed).choice(len(x), 5000, replace=False)]
    return RiskModel(b[name], [b[n] for n in ("xgboost", "logistic_regression")], ref, 5, seed).anchor(features(s["validation"][0]))


def g2(job):
    source, seed = job
    b, s, ys = load(source, seed), split(source, seed), dev_labels(source)
    fit = spare(source, seed, C["g2"]["fit_rows"], np.r_[s["rows"]["train"], s["rows"]["validation"], s["rows"]["dev"]])
    xf = features(data.flows(source)[fit])
    out, meta = {}, dict(source=source)
    for n in DETECTORS:
        m = risk_model(b, n, s, seed)
        sf, wf = m.signals(xf), (b[n].predict(xf) != ys[fit]).astype(int)
        design = lambda v, q: np.c_[v, b[n].margin(q), v[:, 0] * v[:, 2]]
        single = int(np.argmin([aurc(v, wf) for v in sf.T]))
        gbm = LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=.05, min_child_samples=50, monotone_constraints=[1, 1, 1, 0, 0], n_jobs=1,
                             verbose=-1, random_state=seed).fit(design(sf, xf), wf)
        meta[n] = ["uncertainty", "novelty", "disagreement"][single]
        for t in CFG["datasets"]:
            x = features(data.flows(t)[test_rows(t, seed)])
            st = m.signals(x)
            out |= {f"{n}_{t}_pred": b[n].predict(x) == 1, f"{n}_{t}_single": st[:, single], f"{n}_{t}_fused": gbm.predict_proba(design(st, x))[:, 1]}
    save("g2", f"{source}_{seed}", meta, out)


def g8(job):
    exp, seed = job
    source, target = CROSS[exp]
    s, (lab, yl) = split(source, seed), balanced(target, seed, C["g8"]["labels"], 0)
    x, xv, xt = features(s["train"][0]), features(s["validation"][0]), features(data.flows(target)[test_rows(target, seed)])
    auc = lambda a, y: np.array([roc_auc_score(y, c) - .5 for c in a.T])
    a, c = auc(x, s["train"][1]), auc(features(data.flows(target)[lab]), yl)
    agree = np.where(np.sign(a) == np.sign(c), np.minimum(np.abs(a), np.abs(c)), 0)
    keep = np.flatnonzero(agree >= C["g8"]["agreement_min"])
    if not len(keep):
        keep = np.array([int(np.argmax(agree))])
    out = {}
    for name, cols in dict(all=np.arange(x.shape[1]), chosen=keep).items():
        rf = RandomForestClassifier(C["g8"]["trees"], min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=seed).fit(x[:, cols], s["train"][1])
        out[name] = Detector(name, Subset(rf, cols)).calibrate(xv, s["validation"][1], seed).predict(xt) == 1
    save("g8", f"{exp}_{seed}", dict(target=target, columns=keep.tolist()), out)


def g1(job):
    exp, seed = job
    source, target = CROSS[exp]
    s, b, xt, out = split(source, seed)["train"], load(source, seed), features(data.flows(target)[test_rows(target, seed)]), {}
    for n in DETECTORS:
        out[f"zero_{n}"] = b[n].predict(xt) == 1
    for draw in range(C["g1"]["draws"]):
        lab, yl = balanced(target, seed, C["g1"]["labels"], draw)
        x = features(data.flows(target)[lab])
        pick = np.random.default_rng([seed, draw, 8]).choice(len(s[1]), C["g1"]["source_rows"], replace=False)
        for name, kw in dict(pooled=dict(xs=features(s[0][pick]), ys=s[1][pick]), target_only={}).items():
            p, t = few_label(x, yl, xt, seed, rate=C["g1"]["false_alarm_target"], **kw)
            out[f"{name}_{draw}"] = p >= t
    save("g1", f"{exp}_{seed}", dict(target=target), out)


def g11(job):
    source, seed = job
    target = {"cic": "unsw", "unsw": "cic"}[source]
    s, b, (lab, yl) = split(source, seed), load(source, seed), balanced(target, seed, C["g11"]["labels"], 0)
    env, p, out = data.folds(source, s["rows"]["train"]), data.flows(target)[lab], {}
    x = {n: features(data.flows(n)[test_rows(n, seed)]) for n in (source, target)}
    for name in ("candidate", "control"):
        c = C["g11"][name]
        d, cut = fit_joint(c["weights"], s, env, p, yl, seed, c["repeat"], c["epochs"], 3)
        out |= {f"{name}_{source}": d.predict(x[source]) == 1, f"{name}_{target}": d.margin(x[target]) >= cut}
    for name in ("net_base", "net_base_long"):
        out |= {f"{name}_{n}": b[name].predict(v) == 1 for n, v in x.items()}
    save("g11", f"{source}_{seed}", dict(source=source, target=target), out)


def g10(job):
    """Drift run. Training, alarms and past labels use open rows; only predictions are made on reserve rows."""
    name, seed, kind = job
    c, cfg = data.config()["drift"], data.config()
    stamp = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["time"]).time
    y, flows, held = dev_labels(name), data.flows(name), is_holdout(name)
    cut, free = pd.Timestamp("2017-07-06" if name == "cic" else "2015-02-01"), np.zeros(len(stamp), bool)
    free[reserve(name)] = True
    reference, stream = np.flatnonzero((stamp < cut) & ~held), np.flatnonzero(stamp >= cut)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(reference, 60000, replace=False)
    tr, va = np.sort(chosen[:40000]), np.sort(chosen[40000:])
    xt, draw = features(flows[tr]), lambda block: np.sort(rng.choice(block, min(len(block), c["rows_per_window"]), replace=False))
    limit = np.quantile([input_change(xt, features(flows[draw(b)]))["psi"] for b in np.array_split(reference, c["windows"])], c["alarm_quantile"])
    fold = data.folds(name, tr)

    def fit(r, env, v):
        m = baseline("lightgbm", {"num_leaves": 63}, seed).fit(features(flows[r]), y[r]) if kind == "lightgbm" else JointNet(
            cfg["proposed"], cfg["proposed"]["variants"]["full"], seed).fit(flows[r], y[r], env)
        return Detector(kind, m).calibrate(features(flows[v]), y[v], seed)

    static = fit(tr, fold, va)
    use, adwin, past, alarmed, out, alarms = {k: static for k in ("static", "always", "alarm")}, Adwin(), [], False, {}, []
    for t, block in enumerate(np.array_split(stream, c["windows"])):
        w, scored = draw(block[~held[block]]), block[free[block]]
        if past:
            old = np.concatenate(past)
            if np.bincount(y[old], minlength=2).min() >= 20:
                use["always"] = fit(np.r_[tr, np.repeat(old, 3)], np.r_[fold, np.zeros(3 * len(old), int)], np.r_[va, np.repeat(old, 3)])
                if alarmed:
                    use["alarm"] = use["always"]
        x = features(flows[scored])
        out |= {f"rows_{t}": scored} | {f"{k}_{t}": d.predict(x) == 1 for k, d in use.items()}
        xw = features(flows[w])
        error = adwin.update(static.predict(xw) != y[w])
        alarmed = bool(input_change(xt, xw)["psi"] > limit or error)
        alarms.append(alarmed)
        past.append(np.sort(rng.choice(w, int(len(w) * c["label_fraction"]), replace=False)))
    save("g10", f"{name}_{seed}_{kind}", dict(dataset=name, seed=seed, model=kind, alarms=alarms), out)


def g6(job):
    exp, seed = job
    source, _ = ALL[exp]
    b, s, c = load(source, seed), split(source, seed), C["g6"]
    x = features(data.flows(source)[np.random.default_rng(seed).choice(test_rows(source, seed), c["flows"], replace=False)])
    back, xv = features(s["train"][0])[np.random.default_rng(seed).choice(40000, 200, replace=False)], features(s["validation"][0])
    out, meta = {}, dict(target=source)
    for n in DETECTORS:
        m = risk_model(b, n, s, seed)
        trigger = float(np.quantile(m.fast_risk(xv), c["trigger_quantile"]))

        def triggered():
            want = (b[n].predict(x) == 1) | (m.fast_risk(x) > trigger)
            shapley(b[n].margin, np.unique(x[want], axis=0), back, 20, seed)
            return want
        took = {}
        for label, f in dict(every=lambda: shapley(b[n].margin, x, back, 20, seed), triggered=triggered).items():
            times = []
            for _ in range(c["repeats"]):
                start = time.perf_counter()
                f()
                times.append(time.perf_counter() - start)
            took[label] = float(np.median(times))
        meta[n] = took
        out |= {f"{n}_want": triggered(), f"{n}_pred": b[n].predict(x) == 1}
    save("g6", f"{exp}_{seed}", meta, out)


JOBS = dict(g5=[(e, k) for e in ALL for k in C["seeds"]], g2=[(s, k) for s in CFG["datasets"] for k in C["seeds"]], g8=[(e, k) for e in CROSS for k in C["seeds"]],
            g1=[(e, k) for e in CROSS for k in C["seeds"]], g11=[(s, k) for s in CFG["datasets"] for k in C["seeds"]],
            g10=[(n, k, m) for m in reversed(C["g10"]["models"]) for n in CFG["datasets"] for k in C["g10"]["seeds"]], g6=[(e, k) for e in ("E01", "E02") for k in C["seeds"]])


def lock():
    files = sorted(PRED.iterdir())
    want = 2 * sum(map(len, JOBS.values()))
    if len(files) != want:
        raise SystemExit(f"{len(files)} prediction files, expected {want}")
    code = ["configs/xids_completion.yaml", "scripts/run_xids_completion.py", "scripts/explore_xids_completion.py", "results/xids/final/frozen.json"]
    write_lock(LOCK, [SealedLabels(data.POOL / f"{n}_y.npy", name=n) for n in CFG["datasets"]], [f.relative_to(ROOT) for f in files] + code)
    print("locked", len(files) + len(code))


def interval(y, a, b, n, seed):
    """95% paired bootstrap interval of the macro-F1 difference a - b."""
    rng, gaps = np.random.default_rng([seed, 5]), []
    code = y * 4 + a * 2 + b
    for k in rng.multinomial(len(y), np.bincount(code, minlength=8) / len(y), n):
        k = k.reshape(2, 2, 2)
        f = lambda t: (2 * t[1, 1] / max(2 * t[1, 1] + t[0, 1] + t[1, 0], 1) + 2 * t[0, 0] / max(2 * t[0, 0] + t[0, 1] + t[1, 0], 1)) / 2
        gaps.append(f(k.sum(2)) - f(k.sum(1)))
    return np.quantile(gaps, [.025, .975])


def evaluate():
    if (HERE / "verdict.csv").exists():
        raise SystemExit("The reserve was already opened.")
    Y = {n: SealedLabels(data.POOL / f"{n}_y.npy", name=n).open(LOCK).astype(int) for n in CFG["datasets"]}
    frozen, verdict = json.loads((OUT / "frozen.json").read_text())["g5"], []
    get = lambda gap, *k: (np.load(PRED / f"{gap}_{'_'.join(map(str, k))}.npz"), json.loads((PRED / f"{gap}_{'_'.join(map(str, k))}.json").read_text()))
    score = lambda y, h: dict(macro_f1=f1_score(y, h, average="macro"), attack_recall=float(h[y == 1].mean()), fpr=float(h[y == 0].mean()))
    f1 = lambda y, h: score(y, h)["macro_f1"]

    def judge(gap, table, checks):
        pd.DataFrame(table).to_csv(HERE / f"{gap}.csv", index=False)
        for name, value, limit, ok in checks:
            verdict.append(dict(gap=gap.upper(), check=name, value=value, limit=limit, met=bool(ok)))

    t = []
    for exp, seed in JOBS["g1"]:
        z, m = get("g1", exp, seed)
        y = Y[m["target"]][test_rows(m["target"], seed)]
        for k in z.files:
            name, draw = (k, 0) if k.startswith("zero") else k.rsplit("_", 1)
            t.append(dict(experiment=exp, seed=seed, method=name, draw=int(draw), **score(y, z[k])))
    r = pd.DataFrame(t).groupby(["experiment", "seed", "method"])[["macro_f1", "attack_recall", "fpr"]].mean().unstack()
    pooled, zero = r.xs("pooled", axis=1, level=1), r.macro_f1[["zero_lightgbm", "zero_net_full"]].max(axis=1)
    judge("g1", t, [("lowest recall of 12 runs", pooled.attack_recall.min(), ">= 0.80", pooled.attack_recall.min() >= .8),
                    ("highest false alarm rate of 12 runs", pooled.fpr.max(), "<= 0.05", pooled.fpr.max() <= .05),
                    ("smallest macro-F1 gain over zero-shot", (pooled.macro_f1 - zero).min(), "> 0", (pooled.macro_f1 > zero).all())])
    t = []
    for source, seed in JOBS["g2"]:
        z, m = get("g2", source, seed)
        for n in DETECTORS:
            for target in CFG["datasets"]:
                y = Y[target][test_rows(target, seed)]
                wrong, a, b = (z[f"{n}_{target}_pred"] != y).astype(int), z[f"{n}_{target}_fused"], z[f"{n}_{target}_single"]
                rng, gaps = np.random.default_rng(seed), []
                for _ in range(C["g2"]["bootstrap"]):
                    w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                    gaps.append(aurc(a, wrong, weight=w) - aurc(b, wrong, weight=w))
                lo, hi = np.quantile(gaps, [.025, .975])
                t.append(dict(source=source, target=target, seed=seed, detector=n, single=m[n], aurc_fused=aurc(a, wrong), aurc_single=aurc(b, wrong), ci_low=lo, ci_high=hi,
                              better=hi < 0, worse=lo > 0))
    judge("g2", t, [(f"{n}: share of 24 runs clearly better", v.better.mean(), ">= 0.75", v.better.mean() >= .75) for n, v in pd.DataFrame(t).groupby("detector")])
    t = []
    for exp, seed in JOBS["g5"]:
        z, m = get("g5", exp, seed)
        y = Y[m["target"]][z["rows"]]
        for n in DETECTORS:
            rule, wrong = frozen[f"{ALL[exp][0]}|{n}|entropy|{seed}"], z[f"{n}_pred"] != y
            v = rule["sign"] * z[f"{n}_entropy"]
            flag = v > rule["threshold"]
            t.append(dict(experiment=exp, seed=seed, detector=n, wrong=int(wrong.sum()), auroc=auroc(wrong, v), flagged_wrong=flag[wrong].mean(), flagged_correct=flag[~wrong].mean(),
                          flags_that_are_wrong=wrong[flag].mean()))
    k = pd.DataFrame(t).groupby(["experiment", "detector"])[["auroc", "flagged_wrong", "flagged_correct"]].mean()
    judge("g5", t, [(f"{e} {n}: {c}", k.loc[(e, n), c], lim, ok(k.loc[(e, n), c])) for e in ("E01", "E02") for n in DETECTORS for c, lim, ok in (
        ("auroc", ">= 0.80", lambda v: v >= .8), ("flagged_wrong", ">= 0.80", lambda v: v >= .8), ("flagged_correct", "<= 0.20", lambda v: v <= .2))])
    t = []
    for exp, seed in JOBS["g6"]:
        z, m = get("g6", exp, seed)
        y = Y[m["target"]][np.random.default_rng(seed).choice(test_rows(m["target"], seed), C["g6"]["flows"], replace=False)]
        for n in DETECTORS:
            wrong = z[f"{n}_pred"] != y
            t.append(dict(experiment=exp, seed=seed, detector=n, time_saved=1 - m[n]["triggered"] / m[n]["every"], explained=z[f"{n}_want"].mean(), wrong=int(wrong.sum()),
                          errors_explained=z[f"{n}_want"][wrong].mean() if wrong.any() else np.nan))
    k = pd.DataFrame(t)
    judge("g6", t, [("smallest time saved of 24 runs", k.time_saved.min(), ">= 0.50", k.time_saved.min() >= .5),
                    ("smallest share of errors explained of 24 runs", k.errors_explained.min(), ">= 0.80", k.errors_explained.min() >= .8)])
    t = []
    for exp, seed in JOBS["g8"]:
        z, m = get("g8", exp, seed)
        y = Y[m["target"]][test_rows(m["target"], seed)]
        lo, hi = interval(y, z["chosen"].astype(int), z["all"].astype(int), C["g8"]["bootstrap"], seed)
        a, b = score(y, z["chosen"]), score(y, z["all"])
        t.append(dict(experiment=exp, seed=seed, columns=str(m["columns"]), macro_f1=a["macro_f1"], macro_f1_all=b["macro_f1"], ci_low=lo, ci_high=hi, attack_recall=a["attack_recall"],
                      attack_recall_all=b["attack_recall"], fpr=a["fpr"], passed=lo > 0))
    k = pd.DataFrame(t)
    judge("g8", t, [("runs clearly better than all features", int(k.passed.sum()), "12 of 12", k.passed.all())])
    t, share = [], []
    for name, seed, kind in JOBS["g10"]:
        z, m = get("g10", name, seed, kind)
        r = np.concatenate([z[f"rows_{i}"] for i in range(12)])
        for s in ("static", "always", "alarm"):
            t.append(dict(dataset=name, seed=seed, model=kind, strategy=s, alarm_share=np.mean(m["alarms"][:-1]), **score(Y[name][r], np.concatenate([z[f"{s}_{i}"] for i in range(12)]))))
    k = pd.DataFrame(t)
    p, a = k.groupby(["dataset", "model", "strategy"]).macro_f1.mean().unstack(), k.groupby("dataset").alarm_share.mean()
    judge("g10", t, [(f"{i[0]} {i[1]}: macro-F1 gap between always and alarm", abs(v.always - v.alarm), "<= 0.01", abs(v.always - v.alarm) <= .01) for i, v in p.iterrows()] + [
        (f"{n}: share of windows with an alarm", v, "<= 0.50", v <= .5) for n, v in a.items()])
    t = []
    for source, seed in JOBS["g11"]:
        z, m = get("g11", source, seed)
        for target in (source, m["target"]):
            y = Y[target][test_rows(target, seed)]
            t += [dict(source=source, target=target, seed=seed, model=n, **score(y, z[f"{n}_{target}"])) for n in ("candidate", "control", "net_base", "net_base_long")]
    p, checks = pd.DataFrame(t).groupby(["source", "target", "model"]).macro_f1.mean().unstack(), []
    for (a, b), v in p.iterrows():
        gain = v.candidate - v.net_base
        checks.append((f"{a} to {b}: macro-F1 change from net_base", gain, ">= -0.01" if a == b else ">= 0.01", gain >= (-.01 if a == b else .01)))
        if a != b:
            checks.append((f"{a} to {b}: macro-F1 above the control", v.candidate - v.control, "> 0", v.candidate > v.control))
    judge("g11", t, checks)
    v = pd.DataFrame(verdict)
    v.to_csv(HERE / "verdict.csv", index=False)
    print(v.round(4).to_string(index=False))
    print(v.groupby("gap").met.all().map({True: "PASS", False: "FAIL"}).to_string())


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "predict":
        gap = sys.argv[2]
        workers = 1 if gap == "g6" else int(sys.argv[3]) if len(sys.argv) > 3 else 3
        pool(JOBS[gap], globals()[gap], workers)
    else:
        {"lock": lock, "evaluate": evaluate}[sys.argv[1]]()
