"""Method development for the IoT-23 test on three already-used networks: CIC, UNSW and 5G-NIDD. IoT-23 is never read.

    python scripts/external_iot23/develop.py <new output folder> <cache folder outside the repository>

Each network in turn is the "new" network; the other two are sources. Results are for choosing methods, never a claim.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/external_nidd")]

from run import FEATURE_FILE, nidd_labels  # noqa: E402  (scripts/external_nidd/run.py)
from run_xids_final import NET, data, dev_labels, features, np, pd, torch  # noqa: E402
from run_xids_improve import AlignNet, target_rows  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from src.xids.external import score  # noqa: E402
from src.xids.features import NAMES  # noqa: E402
from src.xids.models import best_threshold  # noqa: E402
from src.xids.recovery import calibration as cal  # noqa: E402
from src.xids.recovery.adaptation import FewLabel  # noqa: E402
from src.xids.recovery.partitions import mask  # noqa: E402

NETWORKS, SEEDS, BUDGET = ("cic", "unsw", "nidd"), (11, 22, 42), 500
QUANTILES = (0.04, 0.03, 0.02)


def near_hash(p):
    return pd.util.hash_pandas_object(pd.DataFrame(p[:, 1:]), index=False).to_numpy()


def read(name):
    """primitives, labels, rows that may be trained on, rows that may be scored."""
    if name == "nidd":
        t = pd.read_parquet(FEATURE_FILE)
        y, _ = score.decode(nidd_labels(), t.first_record.to_numpy())
        train, test, _ = score.split(t)
        return t[data.PRIMITIVES].to_numpy(float), y, train, test
    y = dev_labels(name)
    used = np.zeros(len(y), bool)  # evaluation rows of improve_v1 stay out
    for seed in SEEDS:
        used[target_rows(name, seed)["evaluation"]] = True
    return data.flows(name), y, np.flatnonzero(mask(name, "adapt") & ~used), np.flatnonzero(mask(name, "inner") & ~used)


def sample(name, folder):
    """One small fixed sample per network, so that workers never hold a full dataset."""
    p, y, train, test = read(name)
    train, test = pick(train, 60000, 0, 1), pick(test, 40000, 0, 2)
    rows = np.r_[train, test]
    np.savez(folder / f"{name}.npz", p=p[rows], y=y[rows], n=len(train))


def load(folder, name):
    z = np.load(folder / f"{name}.npz")
    n = int(z["n"])
    return z["p"], z["y"], np.arange(n), np.arange(n, len(z["y"]))


def pick(rows, n, *key):
    return rows[np.random.default_rng(list(key)).choice(len(rows), min(n, len(rows)), replace=False)]


def rates(y, h):
    return dict(recall=float(h[y == 1].mean()), fpr=float(h[y == 0].mean()), macro_f1=float(f1_score(y, h, average="macro")))


def job(args):
    target, seed, cache = args
    torch.set_num_threads(1)
    sets = {n: load(cache, n) for n in NETWORKS}
    sources = [n for n in NETWORKS if n != target]
    src = {}
    for i, n in enumerate(sources):
        p, y, train, _ = sets[n]
        r = pick(train, 20000, seed, i, 1)
        src[n] = (features(p[r]), y[r], p[r])
    p, y, train, test = sets[target]
    ev = pick(test, 20000, seed, 2)
    near = near_hash(p)
    xe, ye = features(p[ev]), y[ev]
    lab = pick(train, BUDGET, seed, 3)
    xl, yl = features(p[lab]), y[lab]
    base = dict(target=target, seed=seed)
    g1, extra = [], []

    def record(method, m, s, oof, oy, new_near):
        for q in QUANTILES:
            cut = cal.threshold(oof[oy == 0], "quantile", q)
            g1.append(base | dict(method=method, quantile=q, labelled_attacks=int(yl.sum())) | rates(ye, s >= cut)
                      | {f"no_copy_{k}": v for k, v in rates(ye[~new_near], (s >= cut)[~new_near]).items()})
        return cut

    both = lambda k: (np.concatenate([src[n][0][:k] for n in sources]), np.concatenate([src[n][1][:k] for n in sources]))
    copy = np.isin(near[ev], near[lab])
    priors = [LGBMClassifier(n_estimators=200, num_leaves=31, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed).fit(src[n][0], src[n][1]) for n in sources]
    prior = lambda v: np.column_stack([m.predict_proba(v)[:, 1] for m in priors])
    variants = {f"pooled_{n}": ("pooled", (src[n][0][:5000], src[n][1][:5000]), None) for n in sources}
    variants |= {"pooled_both": ("pooled", both(5000), None), "target_only": ("target_only", both(10), None),
                 "stack_both": ("head", both(2500), prior), "ensemble_both": ("ensemble", both(5000), None)}
    for name, (kind, (xs, ys), pr) in variants.items():
        m = FewLabel(kind, seed, pr).fit(xl, yl, xs, ys)
        record(name, m, m.score(xe), m.oof, yl, copy)

    # active labelling: 200 as they come, then three rounds of 100 flows the current model is least sure about
    pool = pick(train, 40000, seed, 4)
    have = list(pick(pool, 200, seed, 5))
    xs, ys = both(5000)
    for _ in range(3):
        m = FewLabel("pooled", seed).fit(features(p[have]), y[have], xs, ys)
        s = m.score(features(p[pool]))
        cut = cal.threshold(m.oof[y[have][:] == 0], "quantile", .04)
        order = pool[np.argsort(np.abs(s - cut), kind="stable")]
        _, first = np.unique(near[order], return_index=True)  # one of each near copy
        order = order[np.sort(first)]
        have += list(order[~np.isin(near[order], near[have])][:100])
    have = np.array(have)
    m = FewLabel("pooled", seed).fit(features(p[have]), y[have], xs, ys)
    active_copy = np.isin(near[ev], near[have])
    s = m.score(xe)
    for q in QUANTILES:  # the threshold uses only the 200 flows that were labelled as they came
        cut = cal.threshold(m.oof[:200][y[have[:200]] == 0], "quantile", q)
        g1.append(base | dict(method="active_both", quantile=q, labelled_attacks=int(y[have].sum())) | rates(ye, s >= cut)
                  | {f"no_copy_{k}": v for k, v in rates(ye[~active_copy], (s >= cut)[~active_copy]).items()})

    # G5 and G6 on two adapted detectors: do cheap signals find the wrong decisions?
    for name, kind in (("pooled_both", "pooled"), ("ensemble_both", "ensemble")):
        m = FewLabel(kind, seed).fit(xl, yl, *both(5000))
        s, cut = m.score(xe), cal.threshold(m.oof[yl == 0], "quantile", .04)
        wrong = (s >= cut) != ye
        clip = np.clip(s, 1e-6, 1 - 1e-6)
        err = LGBMClassifier(n_estimators=100, num_leaves=7, min_child_samples=10, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed)
        owrong = (m.oof >= cut) != yl
        signals = dict(entropy=-(clip * np.log(clip) + (1 - clip) * np.log(1 - clip)), margin=-np.abs(s - cut))
        if 5 <= owrong.sum() < len(owrong):
            err.fit(np.c_[xl, m.oof, np.abs(m.oof - cut)], owrong)
            signals["error_model"] = err.predict_proba(np.c_[xe, s, np.abs(s - cut)])[:, 1]
        for sig, v in signals.items():
            for budget in (0.3, 0.4, 0.45):
                top = np.argsort(-v, kind="stable")[: int(budget * len(v))]
                extra.append(base | dict(detector=name, signal=sig, budget=budget, errors=int(wrong.sum()), coverage=float(wrong[top].sum() / max(wrong.sum(), 1)),
                                         auroc=float(roc_auc_score(wrong, v)) if 0 < wrong.sum() < len(wrong) else np.nan))

    # G8: choose features from the two sources only, then compare with all 13 on the new network (no target label)
    auc = np.array([[roc_auc_score(src[n][1], src[n][0][:, j]) - .5 for j in range(len(NAMES))] for n in sources])
    agree = np.sign(auc[0]) == np.sign(auc[1])
    choices = {"all": list(range(len(NAMES))),
               "agree": list(np.flatnonzero(agree)),
               "agree_strong": list(np.flatnonzero(agree & (np.abs(auc).min(0) >= .1))),
               "four": [NAMES.index(n) for n in ("log_duration", "log_packet_rate", "log_byte_rate", "no_reply")]}
    xs, ys = both(20000)
    xv, yv = [], []
    for i, n in enumerate(sources):
        pv, yy, _, tv = sets[n]
        r = pick(tv, 5000, seed, i, 6)
        xv.append(features(pv[r]))
        yv.append(yy[r])
    xv, yv = np.concatenate(xv), np.concatenate(yv)
    g8 = []
    for name, cols in choices.items():
        if not cols:
            continue
        model = LGBMClassifier(n_estimators=200, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed).fit(xs[:, cols], ys)
        cut = best_threshold(yv, model.predict_proba(xv[:, cols])[:, 1])
        s = model.predict_proba(xe[:, cols])[:, 1]
        g8.append(base | dict(features=name, count=len(cols), auroc=float(roc_auc_score(ye, s))) | rates(ye, s >= cut))

    # G11: one network over both sources; the generalization term against a control with the same data and epochs
    prim = np.concatenate([src[n][2] for n in sources])
    env = np.repeat([0, 1], [len(src[n][1]) for n in sources])
    free = p[pick(train, 5000, seed, 7)]
    g11 = []
    for budget in (0, 500):
        pp, yy, ee = prim, ys, env
        if budget:
            pp, yy, ee = np.r_[prim, np.repeat(p[lab], 10, 0)], np.r_[ys, np.repeat(yl, 10)], np.r_[env, np.full(5000, 3)]
        for method, lam in (("control", 0.0), ("vrex", 0.1), ("vrex", 1.0), ("coral", 0.1), ("coral", 1.0)):
            net = AlignNet(NET, method, lam, seed, 30).fit(pp, yy, ee, free)
            thresh = best_threshold(yv, 1 / (1 + np.exp(-net.margin(xv))))
            if budget:
                thresh = 1 / (1 + np.exp(-best_threshold_margin(yl, net.margin(xl))))
            z = net.margin(xe)
            own = f1_score(yv, (1 / (1 + np.exp(-net.margin(xv)))) >= thresh, average="macro")
            g11.append(base | dict(labels=budget, method=method, lam=lam, auroc=float(roc_auc_score(ye, z)), own_macro_f1=float(own)) | rates(ye, 1 / (1 + np.exp(-z)) >= thresh))
    print("done", target, seed, flush=True)
    return dict(g1=g1, explain=extra, g8=g8, g11=g11)


def best_threshold_margin(y, margin):
    cuts = np.quantile(margin, np.linspace(0, 1, 201))
    return float(cuts[int(np.argmax([f1_score(y, margin >= c, average="macro") for c in cuts]))])


def main(folder, cache):
    folder.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    for name in NETWORKS:
        sample(name, cache)
        print("sampled", name, flush=True)
    with ProcessPoolExecutor(2) as ex:
        results = list(ex.map(job, [(t, s, cache) for t in NETWORKS for s in SEEDS]))
    for key in ("g1", "explain", "g8", "g11"):
        pd.DataFrame([row for r in results for row in r[key]]).to_csv(folder / f"{key}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
