"""One-time external test of G1, G5, G6, G8, G10 and G11 on IoT-23 (configs/external_iot23/protocol.json).

    python scripts/external_iot23/run.py rehearse <new folder> <cache>   # same code on CIC development flows as a stand-in
    python scripts/external_iot23/run.py lock                            # hash protocol, code, features and inputs
    python scripts/external_iot23/run.py run <cache>                     # once

Order inside a run: labels of the label pool, then every prediction and the timing, then the labels of the test flows.
The cache folder holds data samples and fitted models and must be outside the repository.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/external_nidd"), str(ROOT / "scripts/external_iot23")]

import joblib  # noqa: E402
from develop import best_threshold_margin, pick, read, sample  # noqa: E402
from run_xids_completion import interval  # noqa: E402
from run_xids_final import NET, Detector, JointNet, Subset, baseline, data, features, np, pd, split, torch  # noqa: E402
from run_xids_improve import AlignNet, flag_metrics, flag_threshold, quiet, select  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from src.xids.external import iot23, score  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.recovery import calibration as cal  # noqa: E402
from src.xids.recovery import drift_policy as drift  # noqa: E402
from src.xids.recovery import feature_alignment as align  # noqa: E402
from src.xids.recovery.adaptation import FewLabel  # noqa: E402

SEEDS, SOURCES, G8_SOURCES, KINDS = [11, 22, 42, 101, 202, 303], ("cic", "unsw", "nidd"), ("cic", "unsw"), ("lightgbm", "net_full")
WINDOWS, REFERENCE, FLAG_LIMIT, BUDGET, TIMED = 12, 0.4, 0.20, 0.40, 2000
CONFIG = ROOT / "configs/external_iot23"
PROTOCOL, LOCK = CONFIG / "protocol.json", CONFIG / "lock.json"
FEATURE_FILE = ROOT / "results/final_gap_campaign/iot23_flows_20261227/features.parquet"
ARCHIVE = ROOT / "Data_sets/IoT-23/iot_23_datasets_small.tar.gz"
OUT = ROOT / "results/final_gap_campaign/iot23_score_20261227"


def entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def source_samples(cache, seed):
    """features, labels and primitives of 20000 training flows of each source, and 5000 held flows of it."""
    out = {}
    for i, name in enumerate(SOURCES):
        z = np.load(cache / f"{name}.npz")
        n = int(z["n"])
        tr, held = pick(np.arange(n), 20000, seed, i, 1), pick(np.arange(n, len(z["y"])), 5000, seed, i, 6)
        out[name] = dict(p=z["p"][tr], y=z["y"][tr], held_x=features(z["p"][held]), held_y=z["y"][held])
    return out


def target(cache):
    z = np.load(cache / "target.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def labelled500(t, seed):
    rows = score.sample(t["pool"], seed)
    y = t["y"][rows]
    return rows, y, bool(min(y.sum(), (y == 0).sum()) >= score.FEWEST)


# Jobs (no test label is available to any of them: target.npz holds -1 there) -----------------------------------------
def adapted(cache, folder, seed):
    t, src = target(cache), source_samples(cache, seed)
    rows, yl, valid = labelled500(t, seed)
    if not valid:
        return
    xs = np.concatenate([features(src[n]["p"][:5000]) for n in SOURCES])
    ys = np.concatenate([src[n]["y"][:5000] for n in SOURCES])
    xl, x = features(t["p"][rows]), features(t["p"][t["test"]])
    m = FewLabel("ensemble", seed).fit(xl, yl, xs, ys)
    s, cut = m.score(x), cal.threshold(m.oof[yl == 0], "quantile", .04)
    flag = flag_threshold(entropy(m.oof), pd.Series((m.oof >= cut) != yl), FLAG_LIMIT)
    kw = dict(min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=seed)
    zero = [mm.fit(xs, ys) for mm in (RandomForestClassifier(200, **kw), ExtraTreesClassifier(200, **kw),
                                      LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=5, class_weight="balanced", n_jobs=1, verbose=-1, random_state=seed))]
    mean = lambda v: np.mean([mm.predict_proba(v)[:, 1] for mm in zero], axis=0)
    z = mean(x) >= cal.threshold(mean(xl)[yl == 0], "quantile", .04)
    np.savez_compressed(folder / f"adapted_{seed}.npz", score=s, cut=cut, flag=flag, zero=z)
    joblib.dump(dict(models=m.models, cut=cut, background=features(src["cic"]["p"][:67]).tolist()
                     + features(src["unsw"]["p"][:67]).tolist() + features(src["nidd"]["p"][:66]).tolist()), cache / f"adapted_{seed}.joblib")


def g8(cache, folder, source, seed):
    t = target(cache)
    s = np.load(cache / f"g8_{source}_{seed}.npz")
    pool, y = t["pool"], t["y"]
    rng = np.random.default_rng([seed, 100, 50, 0, 13])
    if min((y[pool] == 1).sum(), (y[pool] == 0).sum()) < 50:
        return
    lab = np.r_[rng.choice(pool[y[pool] == 1], 50, replace=False), rng.choice(pool[y[pool] == 0], 50, replace=False)]
    xt, ys, xv, yv = s["xt"], s["yt"], s["xv"], s["yv"]
    chosen = align.SELECTORS["forward"](xt, ys, features(t["p"][lab]), y[lab], seed)
    x, said = features(t["p"][t["test"]]), {}
    for name, cols in (("all", np.arange(xt.shape[1])), ("chosen", chosen)):
        forest = RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=seed).fit(xt[:, cols], ys)
        said[name] = Detector(name, Subset(forest, cols)).calibrate(xv, yv, seed).predict(x) == 1
    np.savez_compressed(folder / f"g8_{source}_{seed}.npz", columns=chosen, **said)


def g11(cache, folder, seed):
    t, src = target(cache), source_samples(cache, seed)
    rows, yl, valid = labelled500(t, seed)
    if not valid:
        return
    prim, ys = np.concatenate([src[n]["p"] for n in SOURCES]), np.concatenate([src[n]["y"] for n in SOURCES])
    env = np.repeat([0, 1, 2], [len(src[n]["y"]) for n in SOURCES])
    pp, yy, ee = np.r_[prim, np.repeat(t["p"][rows], 10, 0)], np.r_[ys, np.repeat(yl, 10)], np.r_[env, np.full(len(rows) * 10, 3)]
    x, xl, out, own = features(t["p"][t["test"]]), features(t["p"][rows]), {}, {}
    for name, method, lam in (("control", "control", 0.0), ("joint", "vrex", 1.0)):
        net = AlignNet(NET, method, lam, seed, 30).fit(pp, yy, ee)
        cut = best_threshold_margin(yl, net.margin(xl))
        out[name] = net.margin(x) >= cut
        own[name] = {n: float(f1_score(src[n]["held_y"], net.margin(src[n]["held_x"]) >= cut, average="macro")) for n in SOURCES}
    np.savez_compressed(folder / f"g11_{seed}.npz", own=json.dumps(own), **out)


def folds(family, rows):
    """data.folds of the main study: attack families in 3 groups by frequency, normal flows in 3 blocks."""
    f, out = family[rows], np.empty(len(rows), int)
    attack = (f != "-") & (f != "")
    order = pd.Series(f[attack]).value_counts().index
    out[attack] = pd.Series(f[attack]).map({v: i % 3 for i, v in enumerate(order)})
    out[~attack] = np.arange((~attack).sum()) * 3 // max(1, (~attack).sum())
    return out


def g10(cache, folder, kind, seed):
    t, cfg = target(cache), data.config()
    y, p, pos, family = t["y"], t["p"], t["position"], t["family"]
    rng = np.random.default_rng([seed, 10])
    take = lambda b, k: np.sort(rng.choice(b, min(len(b), k), replace=False))
    window = np.minimum(((pos - REFERENCE) / (1 - REFERENCE) * WINDOWS).astype(int), WINDOWS - 1)
    pool, test = t["pool"], t["test"]
    reference = pool[pos[pool] < REFERENCE]
    chosen = rng.choice(reference, min(len(reference), 30000), replace=False)
    tr, va = np.sort(chosen[: len(chosen) * 2 // 3]), np.sort(chosen[len(chosen) * 2 // 3:])
    if min(np.bincount(y[tr], minlength=2).min(), np.bincount(y[va], minlength=2).min()) < 20:
        return
    in_window = lambda rows, m: rows[(pos[rows] >= REFERENCE) & (window[rows] == m)]
    past = [take(w, int(len(w) * 0.1)) for w in (take(in_window(pool, m), 5000) for m in range(WINDOWS))]
    tests = [take(in_window(test, m), 8000) for m in range(WINDOWS)]

    def fit(r, env, v):
        model = baseline("lightgbm", {"num_leaves": 63}, seed).fit(features(p[r]), y[r]) if kind == "lightgbm" else JointNet(
            cfg["proposed"], cfg["proposed"]["variants"]["full"], seed).fit(p[r], y[r], env)
        return Detector(kind, model).calibrate(features(p[v]), y[v], seed)

    env = folds(family, tr)
    model, error, out = fit(tr, env, va), [], {}
    labelled = np.zeros((WINDOWS, WINDOWS, 4))
    for m in range(WINDOWS):
        if m:
            old = np.concatenate(past[:m])
            if np.bincount(y[old], minlength=2).min() >= 20:
                extra = np.repeat(old, 3)
                model = fit(np.r_[tr, extra], np.r_[env, np.zeros(len(extra), int)], np.r_[va, extra])
        error.append(float((model.predict(features(p[va])) != y[va]).mean()))
        for w in range(m, WINDOWS):
            h, yy = model.predict(features(p[past[w]])) == 1, y[past[w]]
            labelled[m, w] = [(h & (yy == 1)).sum(), (h & (yy == 0)).sum(), (~h & (yy == 1)).sum(), (~h & (yy == 0)).sum()]
            out[f"h{m}_{w}"] = model.predict(features(p[tests[w]])) == 1
    np.savez_compressed(folder / f"g10_{kind}_{seed}.npz", labelled=labelled, error=error, **{f"rows{w}": tests[w] for w in range(WINDOWS)}, **out)


def run_job(job):
    fn, *args = job
    torch.set_num_threads(1)
    start = time.time()
    globals()[fn](*args)
    print("predicted", fn, *args[2:], f"{time.time() - start:.0f}s", flush=True)


def timing(cache, folder, seeds, repeats, wait=True):
    """G6: seconds to explain all flows of a batch, against scoring them and explaining the 40% with the highest entropy."""
    t, rows = target(cache), []
    torch.set_num_threads(1)
    for seed in seeds:
        path = cache / f"adapted_{seed}.joblib"
        if not path.exists():
            continue
        d = joblib.load(path)
        background = np.asarray(d["background"], np.float32)
        proba = lambda v: np.mean([m.predict_proba(v)[:, 1] for m in d["models"]], axis=0)
        margin = lambda v: (lambda q: np.log(q / (1 - q)))(np.clip(proba(v), 1e-6, 1 - 1e-6))
        x = features(t["p"][pick(t["test"], TIMED, seed, 20)])
        for repeat in range(repeats):
            load = quiet(25) if wait else np.nan
            for mode in np.random.default_rng([seed, repeat]).permutation(["all", "triggered"]):
                start = time.perf_counter()
                prob = proba(x)
                k = np.arange(len(x)) if mode == "all" else select(entropy(prob), np.arange(len(x)), BUDGET)
                shapley(margin, x[k], background, 20, seed)
                rows.append(dict(seed=seed, repeat=repeat, mode=str(mode), seconds=time.perf_counter() - start, explained=len(k), other_cpu_percent=load))
        print("timed", seed, flush=True)
    pd.DataFrame(rows).to_csv(folder / "G6_TIMING.csv", index=False)


# Judging -------------------------------------------------------------------------------------------------------------
def counts(y, h):
    return [int((h & (y == 1)).sum()), int((h & (y == 0)).sum()), int((~h & (y == 1)).sum()), int((~h & (y == 0)).sum())]


def rates(y, h):
    tp, fp, fn, tn = counts(y, h)
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), macro_f1=drift.macro_f1((tp, fp, fn, tn)), tp=tp, fp=fp, fn=fn, tn=tn)


def judge(t, folder, seeds, yt, capture, strict, resamples):
    """yt: labels of the test flows. strict: positions within the test set that have no near copy in the pool."""
    test = t["test"]
    position_of = np.full(len(t["y"]), -1)
    position_of[test] = np.arange(len(test))
    times = pd.read_csv(folder / "G6_TIMING.csv")
    tables = {k: [] for k in ("G1_RUNS", "G5_RUNS", "G6_RUNS", "G8_RUNS", "G10_RUNS", "G11_RUNS", "PER_CAPTURE")}
    result = {}
    for name, mask in dict(near_copies_removed=np.isin(np.arange(len(test)), strict), near_copies_kept=np.ones(len(test), bool)).items():
        y, passed = yt[mask], {}
        for seed in seeds:
            run = dict(test_set=name, seed=seed)
            _, yl, valid = labelled500(t, seed)
            if not valid or not (folder / f"adapted_{seed}.npz").exists():
                for g in ("G1", "G5", "G6", "G11"):
                    passed.setdefault(g, []).append(False)
                    tables[f"{g}_RUNS"].append(run | dict(valid=False, passed=False, labelled_attacks=int(yl.sum())))
                continue
            z = np.load(folder / f"adapted_{seed}.npz")
            s, h, zero = z["score"][mask], (z["score"] >= z["cut"])[mask], z["zero"][mask]
            m, base = rates(y, h), rates(y, zero)
            ok = m["recall"] >= .8 and m["fpr"] <= .05 and m["recall"] > base["recall"]
            tables["G1_RUNS"].append(run | dict(valid=True, passed=ok, zero_recall=base["recall"], zero_fpr=base["fpr"]) | m)
            passed.setdefault("G1", []).append(ok)
            wrong, e = h != y, entropy(s)
            auc = float(roc_auc_score(wrong, e)) if 0 < wrong.sum() < len(wrong) else float("nan")
            f = flag_metrics(e, pd.Series(wrong), float(z["flag"])) if 0 < wrong.sum() < len(wrong) else dict(error_recall=np.nan, correct_flag_rate=np.nan)
            ok = bool(auc >= .8 and f["error_recall"] >= .8 and f["correct_flag_rate"] <= FLAG_LIMIT)
            tables["G5_RUNS"].append(run | dict(valid=True, passed=ok, auroc=auc, error_recall=f["error_recall"], correct_flag_rate=f["correct_flag_rate"], errors=int(wrong.sum())))
            passed.setdefault("G5", []).append(ok)
            top = np.zeros(len(y), bool)
            top[select(e, np.arange(len(e)), BUDGET)] = True
            sec = times[times.seed == seed].groupby("mode").seconds.median()
            saving, coverage = float(1 - sec["triggered"] / sec["all"]), float(top[wrong].mean()) if wrong.any() else float("nan")
            ok = bool(saving >= .5 and coverage >= .8)
            tables["G6_RUNS"].append(run | dict(valid=True, passed=ok, time_saved=saving, error_coverage=coverage, errors=int(wrong.sum())))
            passed.setdefault("G6", []).append(ok)
            for c in np.unique(capture[mask]):
                pick_c = capture[mask] == c
                tables["PER_CAPTURE"].append(run | dict(capture=c, flows=int(pick_c.sum()), attacks=int(y[pick_c].sum()), errors=int(wrong[pick_c].sum()),
                                                        errors_explained=int((top & wrong)[pick_c].sum())) | rates(y[pick_c], h[pick_c]))
            z = np.load(folder / f"g11_{seed}.npz")
            a, b = rates(y, z["joint"][mask])["macro_f1"], rates(y, z["control"][mask])["macro_f1"]
            own = json.loads(str(z["own"]))
            loss = max(own["control"][n] - own["joint"][n] for n in SOURCES)
            ok = a - b >= .01 and loss <= .01
            tables["G11_RUNS"].append(run | dict(valid=True, passed=ok, macro_f1=a, control_macro_f1=b, gain=a - b, worst_source_loss=loss))
            passed.setdefault("G11", []).append(ok)
        for source in G8_SOURCES:
            for seed in seeds:
                path = folder / f"g8_{source}_{seed}.npz"
                run = dict(test_set=name, source=source, seed=seed)
                if not path.exists():
                    passed.setdefault("G8", []).append(False)
                    tables["G8_RUNS"].append(run | dict(valid=False, passed=False))
                    continue
                z = np.load(path)
                h, g = z["chosen"][mask], z["all"][mask]
                low, high = interval(y, h.astype(int), g.astype(int), resamples, seed)
                tables["G8_RUNS"].append(run | dict(valid=True, passed=bool(low > 0), low=low, high=high, macro_f1=rates(y, h)["macro_f1"], macro_f1_all=rates(y, g)["macro_f1"],
                                                    recall=rates(y, h)["recall"], fpr=rates(y, h)["fpr"], columns=str(z["columns"].tolist())))
                passed.setdefault("G8", []).append(bool(low > 0))
        shares, gaps = [], {}
        for kind in KINDS:
            for seed in seeds:
                path = folder / f"g10_{kind}_{seed}.npz"
                if not path.exists():
                    gaps.setdefault(kind, []).append(float("inf"))
                    continue
                z = np.load(path)
                scored = np.zeros((WINDOWS, WINDOWS, 4))
                for w in range(WINDOWS):
                    at = position_of[z[f"rows{w}"]]
                    use = mask[at]
                    for m in range(w + 1):
                        scored[m, w] = counts(yt[at][use], z[f"h{m}_{w}"][use])
                nothing = np.zeros(WINDOWS, bool)
                run_policy = lambda **kw: drift.outcome(scored, *drift.simulate(scored, z["labelled"], nothing, nothing, z["error"], **kw), .01)
                new = run_policy(use=["error", "benefit"], effect=.01, bucket=True, deploy="refreshed")
                always, static = run_policy(use=[], schedule=np.ones(99, bool)), run_policy(use=[], schedule=np.zeros(99, bool))
                gap = abs(always["macro_f1"] - new["macro_f1"])
                gaps.setdefault(kind, []).append(gap)
                shares.append(new["alarm_share"])
                tables["G10_RUNS"].append(dict(test_set=name, model=kind, seed=seed, gap=gap, alarm_share=new["alarm_share"], macro_f1=new["macro_f1"],
                                               always=always["macro_f1"], static=static["macro_f1"], events=new["events"], events_caught=new["events_caught"]))
        passed["G10"] = [bool(np.mean(gaps[k]) <= .01) for k in KINDS] + [bool(shares and np.mean(shares) <= .5)]
        result[name] = {g: dict(status="CONFIRMED" if v and all(v) else "NOT_CONFIRMED", passed=int(sum(v)), of=len(v)) for g, v in passed.items()}
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{key}.csv", index=False)
    gaps = ("G1", "G5", "G6", "G8", "G10", "G11")
    return {g: dict(status=score.both([r[g]["status"] for r in result.values()])) for g in gaps} | dict(test_sets=result)


# Run -----------------------------------------------------------------------------------------------------------------
def experiment(table, labels, folder, cache, seeds, resamples=500, repeats=5, wait=True, workers=2):
    """table: capture, ts, primitives, group. labels(rows) -> (y, family). folder must be new."""
    folder.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    pool, strict, audit = score.split(table)
    test = np.setdiff1d(np.arange(len(table)), pool)
    y, family = np.full(len(table), -1), np.full(len(table), "", dtype="U64")
    y[pool], family[pool] = labels(pool)  # pool labels only
    order = table.groupby("capture").ts.rank(method="first") - 1
    position = (order / table.groupby("capture").ts.transform("size")).to_numpy()
    np.savez(cache / "target.npz", p=table[data.PRIMITIVES].to_numpy(float), y=y, family=family, position=position, pool=pool, test=test)
    for name in SOURCES:
        sample(name, cache)
    for source in G8_SOURCES:
        for seed in seeds:
            s = split(source, seed)
            (pt, ys), (pv, yv) = s["train"], s["validation"]
            np.savez(cache / f"g8_{source}_{seed}.npz", xt=features(pt), yt=ys, xv=features(pv), yv=yv)
    audit |= dict(test_with_near_copies=len(test), pool_attacks=int((y[pool] == 1).sum()), pool_normal=int((y[pool] == 0).sum()),
                  labelled_500={seed: int(y[score.sample(pool, seed)].sum()) for seed in seeds})
    (folder / "SPLIT_AUDIT.json").write_text(json.dumps(audit, indent=1, default=lambda v: v.item()))
    jobs = [("adapted", cache, folder, s) for s in seeds] + [("g8", cache, folder, n, s) for n in G8_SOURCES for s in seeds]
    jobs += [("g11", cache, folder, s) for s in seeds] + [("g10", cache, folder, k, s) for k in KINDS for s in seeds]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(run_job, jobs))
    timing(cache, folder, seeds, repeats, wait)
    saved = sorted(folder.glob("*.npz")) + [folder / "G6_TIMING.csv"]
    (folder / "PREDICTION_MANIFEST.json").write_text(json.dumps({f.name: score.digest(f) for f in saved}, indent=1))

    yt, _ = labels(test)  # first and only use of the test labels, after every prediction is saved
    result = judge(target(cache), folder, seeds, np.asarray(yt), table.capture.to_numpy()[test], np.flatnonzero(np.isin(test, strict)), resamples)
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=lambda v: v.item()))
    print(json.dumps(result, indent=1, default=lambda v: v.item()))


def locked_files():
    code = [ROOT / p for p in ("scripts/external_iot23/run.py", "scripts/external_iot23/develop.py", "scripts/external_iot23/audit.py", "scripts/external_iot23/extract.py",
                               "src/xids/external/iot23.py", "src/xids/external/score.py", "src/xids/external/nidd.py", "src/xids/data.py", "src/xids/features.py", "src/xids/models.py",
                               "src/xids/robust.py", "src/xids/explain.py", "src/xids/recovery/adaptation.py", "src/xids/recovery/calibration.py", "src/xids/recovery/drift_policy.py",
                               "src/xids/recovery/feature_alignment.py", "scripts/run_xids_final.py", "scripts/run_xids_completion.py", "scripts/run_xids_improve.py",
                               "configs/xids.yaml", "configs/xids_final.yaml")]
    pools = [data.POOL / f"{s}{t}" for s in ("cic", "unsw") for t in (".parquet", "_y.npy")]
    nidd = [ROOT / "results/final_gap_campaign/nidd_flows_20261225/features.parquet", ROOT / "Data_sets/5G-NIDD/BTS1_BTS2_fields_preserved.zip"]
    return [PROTOCOL, FEATURE_FILE, ARCHIVE, *code, *pools, *nidd]


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "rehearse":
        from run_xids_final import dev_labels
        from src.xids.recovery.partitions import mask
        rows = np.sort(np.random.default_rng(5).choice(np.flatnonzero(mask("cic", "inner")), 60000, replace=False))
        d = pd.read_parquet(data.POOL / "cic.parquet", columns=data.PRIMITIVES + ["group", "time"]).iloc[rows].reset_index(drop=True)
        d["ts"], d["capture"] = d.time.astype("int64"), d.time.dt.day_name()
        yd = dev_labels("cic")[rows]
        experiment(d, lambda r: (yd[r], np.where(yd[r] == 1, "attack", "-")), Path(sys.argv[2]), Path(sys.argv[3]), [11], 50, 1, False)
    elif step == "lock":
        score.write_lock(LOCK, locked_files())
        print("locked", len(score.check_lock(LOCK)), "files")
    elif step == "run":
        score.check_lock(LOCK)
        table = pd.read_parquet(FEATURE_FILE)

        def read_labels(rows):
            got = iot23.labels(ARCHIVE, table.iloc[rows][["capture", "uid"]])
            return got.y.to_numpy(int), got.family.to_numpy(str)

        experiment(table, read_labels, OUT, Path(sys.argv[2]), SEEDS)
    else:
        raise SystemExit(__doc__)
