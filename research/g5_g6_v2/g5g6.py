"""G5 and G6 on a new network (protocol.yaml). usage: g5g6.py smoke | g5 | g6 | judge

smoke scores source flows instead of the evaluation flows. g5 trains and saves the detectors and checkers. g6 needs them and runs alone.
Choices the rules leave open, fixed before the first run: probabilities are Platt-scaled on out-of-fold adapt scores; equal risks in G6 are
ordered by entropy and then by flow number; G6 times explanations with 20 SHAP orders, as improve_v1 did. Fewer orders make the risk
scoring a larger part of the time, so this is not in favour of the claim.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "research/phase2_5")]
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from run import Net  # noqa: E402  (the plain network with labelled target flows)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.xids import data  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.final import OUT as FINAL, dev_labels, groups, is_holdout, rows  # noqa: E402

HERE = Path(__file__).parent
P = yaml.safe_load((HERE / "protocol.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "results/g5_g6_v2"
SHAP = ["strength", "conflict", "spread"]
WITH, WITHOUT, RISK = ["entropy", *SHAP, "predicted_class"], ["entropy", "predicted_class"], ["entropy", "distance", "predicted_class"]
JOBS = [(w, k, d) for k in P["seeds"] for w in P["directions"] for d in P["detectors"]]
SALT = 905512377


def check_rules():
    want = (HERE / "protocol.sha256").read_text().split()[0]
    if hashlib.sha256((HERE / "protocol.yaml").read_bytes()).hexdigest() != want:
        raise SystemExit("The approved rules were changed.")


def cluster_ids(name):
    return pd.util.hash_pandas_object(pd.DataFrame(data.flows(name)[:, 1:]), index=False).to_numpy(np.uint64)


def target_parts(name, seed):
    """Rows of the three parts. A cluster falls into one part by its hash; connection groups are kept apart as well."""
    c, g, held = cluster_ids(name), groups(name), is_holdout(name)
    bucket, out, used = pd.util.hash_array(c ^ np.uint64(SALT)) % 10, {}, np.array([], np.uint64)
    for i, (part, (lo, hi)) in enumerate(dict(adapt=(0, 3), checker=(3, 6), evaluation=(6, 10)).items()):
        ok = np.flatnonzero(~held & (bucket >= lo) & (bucket < hi) & ~np.isin(g, used))
        out[part] = np.random.default_rng([seed, i, 61]).choice(ok, P["data"]["target_rows"][part], replace=False)
        used = np.r_[used, g[out[part]]]
    names = list(out)
    for i, a in enumerate(names):
        assert not held[out[a]].any()
        for b in names[i + 1:]:
            assert not np.isin(c[out[a]], c[out[b]]).any() and not np.isin(g[out[a]], g[out[b]]).any()
    return out, c


def balanced(y):
    """Weights with total 1 that give both classes the same share."""
    w = np.where(y == 1, 1 / max((y == 1).sum(), 1), 1 / max((y == 0).sum(), 1))
    return w / w.sum()


class Trees:
    def __init__(self, seed):
        self.m = LGBMClassifier(n_estimators=200, learning_rate=0.1, num_leaves=63, n_jobs=1, random_state=seed, deterministic=True, force_col_wise=True, verbose=-1)

    def fit(self, ps, ys, pt, yt):
        w = np.r_[balanced(ys), balanced(yt)] * len(ys)
        self.m.fit(features(np.r_[ps, pt]), np.r_[ys, yt], sample_weight=w)
        return self

    def margin(self, x):
        return self.m.predict_proba(x, raw_score=True)


class Network:
    def __init__(self, seed):
        self.n = Net(seed)

    def fit(self, ps, ys, pt, yt):
        self.n.fit(ps, ys, pt, (pt, yt))
        return self

    def margin(self, x):
        return self.n.margin(x)


class Adapted:
    """Detector trained on source and adapt flows. Platt scaling and cut-off come from out-of-fold adapt scores."""

    def __init__(self, kind, seed, ps, ys, pt, yt, cluster):
        make = lambda: (Trees if kind == "lightgbm" else Network)(seed)
        oof = np.empty(len(yt))
        for a, b in GroupKFold(5).split(pt, yt, cluster):
            oof[b] = make().fit(ps, ys, pt[a], yt[a]).margin(features(pt[b]))
        self.platt = LogisticRegression().fit(oof[:, None], yt)
        self.threshold = float(np.nextafter(np.quantile(self.platt.predict_proba(oof[yt == 0, None])[:, 1], 0.96, method="higher"), 2))
        self.model = make().fit(ps, ys, pt, yt)

    def margin(self, x):
        return self.model.margin(x)

    def probability(self, x):
        return self.platt.predict_proba(self.margin(x)[:, None])[:, 1]


def cheap(d, x):
    p = d.probability(x)
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return pd.DataFrame(dict(entropy=-(q * np.log(q) + (1 - q) * np.log(1 - q)), distance=np.abs(p - d.threshold), predicted_class=(p >= d.threshold).astype(int), probability=p))


def shap_signals(phi):
    size = np.abs(phi)
    s = np.maximum(size.sum(1), 1e-12)
    q = size / s[:, None]
    return pd.DataFrame(dict(strength=s, conflict=1 - np.abs(phi.sum(1)) / s, spread=-(q * np.log(np.where(q > 0, q, 1))).sum(1) / np.log(phi.shape[1])))


def explain(d, x, back, seed, orders):
    return np.concatenate([shapley(d.margin, x[i:i + 5000], back, orders, seed)[0] for i in range(0, len(x), 5000)])


def tree(seed):
    c = P["g5"]
    return DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, class_weight="balanced", random_state=seed)


def lowest_cut(score, wrong, share):
    """Lowest cut-off that flags at most this share of the correct decisions. Scores at the cut-off are flagged."""
    ok = np.sort(score[~wrong])
    return next((float(t) for t in np.unique(score) if (len(ok) - np.searchsorted(ok, t, "left")) / len(ok) <= share), float("inf"))


def checker(t, wrong, cluster, columns, seed):
    if min(wrong.sum(), (~wrong).sum()) < 1:
        raise ValueError("The checker flows hold only one kind of decision")
    oof = np.empty(len(t))
    for a, b in GroupKFold(5).split(t, wrong, cluster):
        m = tree(seed).fit(t.iloc[a][columns], wrong[a])
        oof[b] = m.predict_proba(t.iloc[b][columns])[:, 1] if len(m.classes_) == 2 else 0.0
    return tree(seed).fit(t[columns], wrong), lowest_cut(oof, wrong, 0.15)


def plain_metrics(y, h):
    from sklearn.metrics import f1_score
    return dict(macro_f1=float(f1_score(y, h, average="macro")), recall=float(h[y == 1].mean()), fpr=float(h[y == 0].mean()))


def prepare(way, seed, smoke):
    source, target = P["directions"][way]
    r, c = target_parts(target, seed)
    fs, ys, ft, yt = data.flows(source), dev_labels(source), data.flows(target), dev_labels(target)
    rs = rows(source, seed)
    part = {k: (ft[r[k]], yt[r[k]], c[r[k]], r[k]) for k in ("adapt", "checker")}
    if smoke:
        e = rs["validation"][:1500]
        part["evaluation"] = (fs[e], ys[e], cluster_ids(source)[e], e)
    else:
        part["evaluation"] = (ft[r["evaluation"]], yt[r["evaluation"]], c[r["evaluation"]], r["evaluation"])
    assert all((v[1] >= 0).all() for v in part.values())
    ps = fs[rs["train"]]
    back = features(ps[np.random.default_rng([seed, 62]).choice(len(ps), 200, replace=False)])
    known = pd.util.hash_pandas_object(pd.DataFrame(ps[:, 1:]), index=False).to_numpy(np.uint64)
    return source, ps, ys[rs["train"]], part, back, np.r_[known, part["adapt"][2], part["checker"][2]]


def g5(job, smoke=False):
    way, seed, kind = job
    torch.set_num_threads(1)
    base, orders = dict(direction=way, seed=seed, detector=kind), 10 if smoke else P["g5"]["shap_orders"]
    name = OUT / ("smoke" if smoke else "parts") / f"g5_{way}_{seed}_{kind}"
    if name.with_suffix(".json").exists():
        return json.loads(name.with_suffix(".json").read_text())
    try:
        start = time.time()
        source, ps, ys, part, back, known = prepare(way, seed, smoke)
        d = Adapted(kind, seed, ps, ys, *part["adapt"][:3])
        t, wrong = {}, {}
        for k in ("checker", "evaluation"):
            x = features(part[k][0])
            t[k] = pd.concat([cheap(d, x), shap_signals(explain(d, x, back, seed, orders))], axis=1)
            wrong[k] = t[k].predicted_class.to_numpy() != part[k][1]
        use = {k: checker(t["checker"], wrong["checker"], part["checker"][2], c, seed) for k, c in (("with", WITH), ("without", WITHOUT), ("risk", RISK))}
        score = {k: use[k][0].predict_proba(t["evaluation"][c])[:, 1] for k, c in (("with", WITH), ("without", WITHOUT))}
        y, w, cl = part["evaluation"][1], wrong["evaluation"], part["evaluation"][2]
        flag, fresh = score["with"] >= use["with"][1], ~np.isin(cl, known)
        ids, inverse = np.unique(cl, return_inverse=True)
        rng, gaps = np.random.default_rng([seed, 63]), []
        for _ in range(P["intervals"] if isinstance(P["intervals"], int) else 300):
            v = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse]
            if v[w].sum() and v[~w].sum():
                gaps.append(roc_auc_score(w, score["with"], sample_weight=v) - roc_auc_score(w, score["without"], sample_weight=v))
        old = joblib.load(FINAL / f"models_{source}_{seed}.joblib")["lightgbm" if kind == "lightgbm" else "net_full"]
        view = lambda q: dict(errors=int(w[q].sum()), auroc=float(roc_auc_score(w[q], score["with"][q])), wrong_flagged=float(flag[q][w[q]].mean()), correct_flagged=float(flag[q][~w[q]].mean())) if w[q].any() and (~w[q]).any() else dict(errors=int(w[q].sum()))
        out = base | view(np.ones(len(w), bool)) | {f"fresh_{k}": v for k, v in view(fresh).items()} | dict(
            fresh_flows=int(fresh.sum()), checker_errors=int(wrong["checker"].sum()), auroc_without_shap=float(roc_auc_score(w, score["without"])),
            auroc_entropy=float(roc_auc_score(w, t["evaluation"].entropy)), shap_gain_low=float(np.quantile(gaps, .025)), shap_gain_high=float(np.quantile(gaps, .975)),
            **plain_metrics(y, t["evaluation"].predicted_class.to_numpy()), **{f"unadapted_{k}": v for k, v in plain_metrics(y, old.predict(features(part["evaluation"][0]))).items()},
            seconds=time.time() - start)
        name.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(detector=d, risk=use["risk"][0]), name.with_suffix(".joblib"), compress=3)
    except Exception as e:  # a failed run stays in the table and counts as not met
        name.parent.mkdir(parents=True, exist_ok=True)
        name.with_suffix(".error.txt").write_text(traceback.format_exc())
        out = base | dict(failed=repr(e))
        print(out, flush=True)
        return out
    name.with_suffix(".json").write_text(json.dumps(out))
    print("g5", *job, round(out["seconds"]), "s", flush=True)
    return out


def pick(risk_model, t, budget):
    """The riskiest share. Equal risks are ordered by entropy, then by flow number."""
    r = risk_model.predict_proba(t[RISK])[:, 1]
    return np.lexsort((np.arange(len(t)), -t.entropy.to_numpy(), -r))[:int(budget * len(t))]


def watched(f):
    """Seconds of f and the mean CPU share of all other programs meanwhile."""
    me, cores = psutil.Process(), psutil.cpu_count()
    busy = lambda: sum(psutil.cpu_times()[:2]) - sum(me.cpu_times()[:2])
    b, s = busy(), time.perf_counter()
    f()
    took = time.perf_counter() - s
    return took, max(0.0, 100 * (busy() - b) / (took * cores))


def g6(job, smoke=False):
    way, seed, kind = job
    torch.set_num_threads(1)
    c, orders = P["g6"], 10 if smoke else 20
    folder = OUT / ("smoke" if smoke else "parts")
    base, name = dict(direction=way, seed=seed, detector=kind), folder / f"g6_{way}_{seed}_{kind}.json"
    if name.exists():
        return json.loads(name.read_text())
    saved = folder / f"g5_{way}_{seed}_{kind}.joblib"
    if not saved.exists():
        return base | dict(failed="no G5 model")
    m = joblib.load(saved)
    d, risk = m["detector"], m["risk"]
    _, _, _, part, back, known = prepare(way, seed, smoke)
    n = min(c["flows"], len(part["evaluation"][1]))
    i = np.random.default_rng([seed, 64]).choice(len(part["evaluation"][1]), n, replace=False)
    x, y, fresh = features(part["evaluation"][0][i]), part["evaluation"][1][i], ~np.isin(part["evaluation"][2][i], known)
    t = cheap(d, x)
    wrong, k = t.predicted_class.to_numpy() != y, pick(risk, t, c["budget"])
    chosen = np.isin(np.arange(n), k)
    share = lambda s, q: float(s[wrong & q].mean()) if (wrong & q).any() else None
    size, all_of = len(k), np.ones(n, bool)
    by_entropy = np.isin(np.arange(n), np.argsort(-t.entropy.to_numpy(), kind="stable")[:size])
    by_chance = np.isin(np.arange(n), np.random.default_rng([seed, 65]).choice(n, size, replace=False))

    def everything():
        d.probability(x)
        explain(d, x, back, seed, orders)

    def policy():
        v = cheap(d, x)
        explain(d, x[pick(risk, v, c["budget"])], back, seed, orders)

    policy()  # warm-up
    times, quiet = [], True
    for repeat in range(2 if smoke else c["timing"]["repeats"]):
        for attempt in range(3):
            order = [everything, policy] if (repeat + attempt) % 2 else [policy, everything]
            r = {f.__name__: watched(f) for f in order}
            other = max(v[1] for v in r.values())
            if other < 25:
                break
        quiet &= other < 25
        times.append(dict(all=r["everything"][0], policy=r["policy"][0], other_cpu=other, attempts=attempt + 1))
    saving = [1 - v["policy"] / v["all"] for v in times]
    out = base | dict(errors=int(wrong.sum()), errors_explained=share(chosen, all_of), fresh_errors=int((wrong & fresh).sum()), fresh_errors_explained=share(chosen, fresh),
                      entropy_errors_explained=share(by_entropy, all_of), random_errors_explained=share(by_chance, all_of), time_saved=min(saving), time_saved_median=float(np.median(saving)), quiet=bool(quiet), times=times)
    name.write_text(json.dumps(out))
    print("g6", *job, flush=True)
    return out


def judge():
    a = pd.DataFrame([json.loads(f.read_text()) if (f := OUT / f"parts/g5_{w}_{k}_{d}.json").exists() else dict(direction=w, seed=k, detector=d) for w, k, d in JOBS])
    b = pd.DataFrame([json.loads(f.read_text()) if (f := OUT / f"parts/g6_{w}_{k}_{d}.json").exists() else dict(direction=w, seed=k, detector=d) for w, k, d in JOBS])
    q, e = P["g5"]["accept"], P["g6"]["accept"]
    a["passed"] = (a.errors >= 20) & (a.auroc >= q["auroc_min"]) & (a.wrong_flagged >= q["wrong_flagged_min"]) & (a.correct_flagged <= q["correct_flagged_max"])
    a["shap_adds"] = a.shap_gain_low > 0
    b["passed"] = (b.errors >= 20) & b.quiet.fillna(False).astype(bool) & (b.time_saved >= e["time_saved_min"]) & (b.errors_explained >= e["errors_explained_min"])
    a.to_csv(OUT / "g5_runs.csv", index=False)
    b.drop(columns=["times"], errors="ignore").to_csv(OUT / "g6_runs.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("G5 passed", int(a.passed.sum()), "of 24; SHAP adds in", int(a.shap_adds.sum()))
    print(a[["direction", "seed", "detector", "checker_errors", "errors", "auroc", "wrong_flagged", "correct_flagged", "auroc_without_shap", "auroc_entropy", "shap_gain_low", "macro_f1", "recall", "fpr", "unadapted_macro_f1", "passed"]].round(3).to_string())
    print("G6 passed", int(b.passed.sum()), "of 24")
    print(b[["direction", "seed", "detector", "errors", "errors_explained", "entropy_errors_explained", "random_errors_explained", "fresh_errors_explained", "time_saved", "time_saved_median", "quiet", "passed"]].round(3).to_string())


if __name__ == "__main__":
    check_rules()
    OUT.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1]
    if stage == "smoke":
        for d in P["detectors"]:
            print(g5(("CIC_to_UNSW", 11, d), True))
            print(g6(("CIC_to_UNSW", 11, d), True))
    elif stage == "g5":
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(g5, JOBS))
    elif stage == "g6":
        for j in JOBS:
            g6(j)
    else:
        judge()
