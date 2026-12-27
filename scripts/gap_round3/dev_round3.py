"""Development of G6 (which flows to explain) and G8 (feature choice) on the four networks already used. ToN-IoT is never read.

    python scripts/gap_round3/dev_round3.py <new output folder> <cache of the IoT-23 run>

IoT-23 labels were used by its own one-time test; here it is development data only. Results choose methods, never a claim.
"""
from __future__ import annotations

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/external_nidd"), str(ROOT / "scripts/external_iot23")]

from develop import near_hash, pick  # noqa: E402  (scripts/external_iot23/develop.py)
from run_xids_final import Detector, Subset, data, features, np, pd, torch  # noqa: E402
from run_xids_improve import select  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from src.xids.external import iot23  # noqa: E402
from src.xids.recovery import calibration as cal  # noqa: E402
from src.xids.recovery import feature_alignment as align  # noqa: E402
from src.xids.recovery.adaptation import FewLabel  # noqa: E402
from src.xids.recovery.drift_policy import macro_f1  # noqa: E402

# loaded by path: scripts/external_nidd has a run.py too
_spec = importlib.util.spec_from_file_location("iot_run", ROOT / "scripts/external_iot23/run.py")
iot_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(iot_run)
ARCHIVE, FEATURE_FILE, entropy = iot_run.ARCHIVE, iot_run.FEATURE_FILE, iot_run.entropy

NETWORKS, SEEDS, BUDGETS = ("cic", "unsw", "nidd", "iot23"), (11, 22, 42), (0.40, 0.45)


def iot_sample(cache):
    """p, y and the train/test boundary, in the layout of the other networks' samples."""
    path = cache / "iot23_dev.npz"
    if path.exists():
        return
    z = np.load(cache / "target.npz")
    train, test = pick(z["pool"], 60000, 0, 1), pick(z["test"], 40000, 0, 2)
    table = pd.read_parquet(FEATURE_FILE, columns=["capture", "uid"])
    y_test = iot23.labels(ARCHIVE, table.iloc[test]).y.to_numpy(int)
    np.savez(path, p=z["p"][np.r_[train, test]], y=np.r_[z["y"][train], y_test], n=len(train))


def load(cache, name):
    z = np.load(cache / ("iot23_dev.npz" if name == "iot23" else f"{name}.npz"))
    n = int(z["n"])
    return z["p"], z["y"], np.arange(n), np.arange(n, len(z["y"]))


def rank(v):
    return pd.Series(v).rank(pct=True).to_numpy()


def counts(y, h):
    return (h & (y == 1)).sum(), (h & (y == 0)).sum(), (~h & (y == 1)).sum(), (~h & (y == 0)).sum()


def job(args):
    target, seed, cache = args
    torch.set_num_threads(1)
    p, y, train, test = load(cache, target)
    ev, lab = pick(test, 20000, seed, 2), pick(train, 500, seed, 3)
    x, ye, xl, yl = features(p[ev]), y[ev], features(p[lab]), y[lab]
    strict = ~np.isin(near_hash(p[ev]), near_hash(p[train]))

    # G6
    xs, ys = [], []
    for i, n in enumerate(n for n in NETWORKS if n != target):
        ps, yy, tr, _ = load(cache, n)
        r = pick(tr, 5000, seed, i, 1)
        xs.append(features(ps[r]))
        ys.append(yy[r])
    m = FewLabel("ensemble", seed).fit(xl, yl, np.concatenate(xs), np.concatenate(ys))
    each = np.column_stack([mm.predict_proba(x)[:, 1] for mm in m.models])
    s, cut = each.mean(1), cal.threshold(m.oof[yl == 0], "quantile", .04)
    wrong = (s >= cut) != ye
    logit = lambda v: np.log(np.clip(v, 1e-3, 1 - 1e-3) / (1 - np.clip(v, 1e-3, 1 - 1e-3)))
    mean, sd = xl.mean(0), xl.std(0) + 1e-6
    distance = NearestNeighbors(n_neighbors=5).fit((xl - mean) / sd).kneighbors((x - mean) / sd)[0].mean(1)
    signals = dict(entropy=entropy(s), margin=-np.abs(logit(s) - logit(cut)), disagree=each.std(1), distance=distance)
    owrong = (m.oof >= cut) != yl
    if 5 <= owrong.sum() < len(owrong):
        err = LGBMClassifier(n_estimators=100, num_leaves=7, min_child_samples=10, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed)
        signals["error_model"] = err.fit(np.c_[xl, m.oof, np.abs(m.oof - cut)], owrong).predict_proba(np.c_[x, s, np.abs(s - cut)])[:, 1]
    for name in ("margin+disagree", "margin+distance", "entropy+distance", "entropy+disagree", "margin+disagree+distance"):
        signals[name] = sum(rank(signals[k]) for k in name.split("+"))
    g6 = []
    for name, v in signals.items():
        for budget in BUDGETS:
            top = np.zeros(len(ye), bool)
            top[select(v, np.arange(len(v)), budget)] = True
            sv, sw = v[strict], wrong[strict]  # as judged: the budget is spent inside the strict set itself
            own = np.zeros(len(sv), bool)
            own[select(sv, np.arange(len(sv)), budget)] = True
            g6.append(dict(target=target, seed=seed, signal=name, budget=budget, strict_flows=int(strict.sum()), strict_errors=int(sw.sum()), errors=int(wrong.sum()),
                           coverage=float(top[wrong].mean()) if wrong.any() else 1.0,
                           strict_coverage=float(own[sw].mean()) if sw.any() else 1.0))

    # G8
    g8 = []
    for source in ("cic", "unsw"):
        if source == target:
            continue
        z = np.load(cache / f"g8_{source}_{seed}.npz")
        xt, yt, xv, yv = z["xt"], z["yt"], z["xv"], z["yv"]
        rng = np.random.default_rng([seed, 100])
        pool = train
        hundred = np.r_[rng.choice(pool[y[pool] == 1], 50, replace=False), rng.choice(pool[y[pool] == 0], 50, replace=False)]
        keep = rng.choice(len(yt), min(5000, len(yt)), replace=False)

        def source_only(cols, lab_rows):
            forest = RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=seed).fit(xt[:, cols], yt)
            return Detector("all", Subset(forest, cols)).calibrate(xv, yv, seed).predict(x) == 1

        def with_target(cols, lab_rows):
            few = FewLabel("pooled", seed).fit(features(p[lab_rows])[:, cols], y[lab_rows], xt[keep][:, cols], yt[keep])
            return few.score(x[:, cols]) >= cal.threshold(few.oof[y[lab_rows] == 0], "quantile", .04)

        everything = np.arange(xt.shape[1])
        for treatment, train_fn in (("source_only", source_only), ("with_target", with_target)):
            for labels, rows in ((100, hundred), (500, lab)):
                base = train_fn(everything, rows)
                for selector, fn in align.SELECTORS.items():
                    cols = fn(xt, yt, features(p[rows]), y[rows], seed)
                    h = train_fn(cols, rows)
                    out = dict(target=target, source=source, seed=seed, treatment=treatment, labels=labels, selector=selector, count=len(cols))
                    for tag, mask in (("", np.ones(len(ye), bool)), ("strict_", strict)):
                        a, b = macro_f1(counts(ye[mask], h[mask])), macro_f1(counts(ye[mask], base[mask]))
                        out |= {tag + "gain": a - b, tag + "macro_f1": a}
                    g8.append(out)
    print("done", target, seed, flush=True)
    return dict(g6=g6, g8=g8)


def main(folder, cache):
    folder.mkdir(parents=True, exist_ok=False)
    iot_sample(cache)
    with ProcessPoolExecutor(2) as ex:
        results = list(ex.map(job, [(t, s, cache) for t in NETWORKS for s in SEEDS]))
    for key in ("g6", "g8"):
        pd.DataFrame([row for r in results for row in r[key]]).to_csv(folder / f"{key}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
