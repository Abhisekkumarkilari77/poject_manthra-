"""One-time test of G6, G8 and G10 on ToN-IoT (configs/gap_round3/protocol.json).

    python scripts/gap_round3/score_toniot.py rehearse <new folder> <cache>   # same code on CIC development flows as a stand-in
    python scripts/gap_round3/score_toniot.py lock                            # hash protocol, code, features and inputs
    python scripts/gap_round3/score_toniot.py run <cache>                     # once

Order inside a run: labels of the label pool, then every prediction and the timing, then the labels of the test flows.
The cache folder holds data samples and fitted models and must be outside the repository.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/external_nidd"), str(ROOT / "scripts/external_iot23"), str(ROOT / "scripts/gap_round3")]

# loaded by path: scripts/external_nidd has a run.py too
_spec = importlib.util.spec_from_file_location("iot_run", ROOT / "scripts/external_iot23/run.py")
iot_run = importlib.util.module_from_spec(_spec)
sys.modules["iot_run"] = iot_run
_spec.loader.exec_module(iot_run)

import joblib  # noqa: E402
import toniot  # noqa: E402
from develop import pick, sample  # noqa: E402  (scripts/external_iot23/develop.py)
from run_xids_completion import interval  # noqa: E402
from run_xids_final import data, features, np, pd, split, torch  # noqa: E402
from run_xids_improve import quiet, select  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402

from src.xids.external import score  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.recovery import calibration as cal  # noqa: E402
from src.xids.recovery import drift_policy as drift  # noqa: E402
from src.xids.recovery.adaptation import FewLabel  # noqa: E402

SEEDS, G8_SOURCES, KINDS = iot_run.SEEDS, iot_run.G8_SOURCES, iot_run.KINDS
SOURCES = ("cic", "unsw", "nidd", "iot23")
WINDOWS, REFERENCE, BUDGET, TIMED = iot_run.WINDOWS, iot_run.REFERENCE, 0.45, iot_run.TIMED
CONFIG = ROOT / "configs/gap_round3"
PROTOCOL, LOCK = CONFIG / "protocol.json", CONFIG / "lock.json"
FEATURE_FILE = ROOT / "results/final_gap_campaign/toniot_flows_20261227/features.parquet"
ARCHIVE = ROOT / "Data_sets/ToN-IoT-Processed-Network.zip"
IOT_SAMPLE = ROOT / "results/final_gap_campaign/round3_develop_20261227/iot23_sample.npz"
OUT = ROOT / "results/final_gap_campaign/toniot_score_20261227"


def source_train(cache, name, seed, i):
    """5000 training flows of one source network."""
    z = np.load(IOT_SAMPLE if name == "iot23" else cache / f"{name}.npz")
    r = pick(np.arange(int(z["n"])), 5000, seed, i, 1)
    return features(z["p"][r]), z["y"][r]


def risk(error, x, s, cut):
    """How likely each decision is wrong: the error model, or the entropy when it could not be fitted."""
    return iot_run.entropy(s) if error is None else error.predict_proba(np.c_[x, s, np.abs(s - cut)])[:, 1]


def adapted(cache, folder, seed):
    t = iot_run.target(cache)
    rows, yl, valid = iot_run.labelled500(t, seed)
    if not valid:
        return
    parts = [source_train(cache, n, seed, i) for i, n in enumerate(SOURCES)]
    xs, ys = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    xl, x = features(t["p"][rows]), features(t["p"][t["test"]])
    m = FewLabel("ensemble", seed).fit(xl, yl, xs, ys)
    s, cut = m.score(x), cal.threshold(m.oof[yl == 0], "quantile", .04)
    wrong, error = (m.oof >= cut) != yl, None
    if 5 <= wrong.sum() < len(wrong):
        error = LGBMClassifier(n_estimators=100, num_leaves=7, min_child_samples=10, class_weight="balanced", n_jobs=1, verbose=-1,
                               random_state=seed).fit(np.c_[xl, m.oof, np.abs(m.oof - cut)], wrong)
    np.savez_compressed(folder / f"adapted_{seed}.npz", score=s, cut=cut, risk=risk(error, x, s, cut), error_model=error is not None)
    joblib.dump(dict(models=m.models, cut=cut, error=error, background=np.concatenate([p[0][:50] for p in parts])), cache / f"adapted_{seed}.joblib")


def run_job(job):
    name, *args = job
    torch.set_num_threads(1)
    start = time.time()
    {"adapted": adapted, "g8": iot_run.g8, "g10": iot_run.g10}[name](*args)
    print("predicted", name, *args[2:], f"{time.time() - start:.0f}s", flush=True)


def timing(cache, folder, seeds, repeats, wait=True):
    """G6: seconds to explain all flows of a batch, against scoring them, ranking the risk and explaining the riskiest 45%."""
    t, rows = iot_run.target(cache), []
    torch.set_num_threads(1)
    for seed in seeds:
        path = cache / f"adapted_{seed}.joblib"
        if not path.exists():
            continue
        d = joblib.load(path)
        proba = lambda v: np.mean([m.predict_proba(v)[:, 1] for m in d["models"]], axis=0)
        margin = lambda v: (lambda q: np.log(q / (1 - q)))(np.clip(proba(v), 1e-6, 1 - 1e-6))
        x = features(t["p"][pick(t["test"], TIMED, seed, 20)])
        for repeat in range(repeats):
            load = quiet(25) if wait else np.nan
            for mode in np.random.default_rng([seed, repeat]).permutation(["all", "triggered"]):
                start = time.perf_counter()
                prob = proba(x)
                k = np.arange(len(x)) if mode == "all" else select(risk(d["error"], x, prob, d["cut"]), np.arange(len(x)), BUDGET)
                shapley(margin, x[k], d["background"], 20, seed)
                rows.append(dict(seed=seed, repeat=repeat, mode=str(mode), seconds=time.perf_counter() - start, explained=len(k), other_cpu_percent=load))
        print("timed", seed, flush=True)
    pd.DataFrame(rows).to_csv(folder / "G6_TIMING.csv", index=False)


def judge(t, folder, seeds, yt, strict, resamples):
    """yt: labels of the test flows. strict: positions within the test set that have no near copy in the pool."""
    test = t["test"]
    position_of = np.full(len(t["y"]), -1)
    position_of[test] = np.arange(len(test))
    times = pd.read_csv(folder / "G6_TIMING.csv")
    tables = {"G6_RUNS": [], "G8_RUNS": [], "G10_RUNS": []}
    result = {}
    for name, mask in dict(near_copies_removed=np.isin(np.arange(len(test)), strict), near_copies_kept=np.ones(len(test), bool)).items():
        y, passed = yt[mask], {}
        for seed in seeds:
            run = dict(test_set=name, seed=seed)
            if not (folder / f"adapted_{seed}.npz").exists():
                passed.setdefault("G6", []).append(False)
                tables["G6_RUNS"].append(run | dict(valid=False, passed=False))
                continue
            z = np.load(folder / f"adapted_{seed}.npz")
            wrong = (z["score"] >= z["cut"])[mask] != y
            top = np.zeros(len(y), bool)
            top[select(z["risk"][mask], np.arange(len(y)), BUDGET)] = True  # the budget is spent within this test set
            sec = times[times.seed == seed].groupby("mode").seconds.median()
            saving, coverage = float(1 - sec["triggered"] / sec["all"]), float(top[wrong].mean()) if wrong.any() else float("nan")
            ok = bool(saving >= .5 and coverage >= .8)
            tables["G6_RUNS"].append(run | dict(valid=True, passed=ok, time_saved=saving, error_coverage=coverage, flows=len(y),
                                                errors=int(wrong.sum()), error_model=bool(z["error_model"])))
            passed.setdefault("G6", []).append(ok)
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
                tables["G8_RUNS"].append(run | dict(valid=True, passed=bool(low > 0), low=low, high=high, macro_f1=iot_run.rates(y, h)["macro_f1"],
                                                    macro_f1_all=iot_run.rates(y, g)["macro_f1"], columns=str(z["columns"].tolist())))
                passed.setdefault("G8", []).append(bool(low > 0))
        shares, gaps, static_gaps = [], {}, {}
        for kind in KINDS:
            for seed in seeds:
                path = folder / f"g10_{kind}_{seed}.npz"
                if not path.exists():
                    gaps.setdefault(kind, []).append(float("inf"))
                    static_gaps.setdefault(kind, []).append(0.0)
                    continue
                z = np.load(path)
                scored = np.zeros((WINDOWS, WINDOWS, 4))
                for w in range(WINDOWS):
                    at = position_of[z[f"rows{w}"]]
                    use = mask[at]
                    for m in range(w + 1):
                        scored[m, w] = iot_run.counts(yt[at][use], z[f"h{m}_{w}"][use])
                nothing = np.zeros(WINDOWS, bool)
                run_policy = lambda **kw: drift.outcome(scored, *drift.simulate(scored, z["labelled"], nothing, nothing, z["error"], **kw), .01)
                new = run_policy(use=["error", "benefit"], effect=.01, bucket=True, deploy="refreshed")
                always, static = run_policy(use=[], schedule=np.ones(99, bool)), run_policy(use=[], schedule=np.zeros(99, bool))
                gap, static_gap = abs(always["macro_f1"] - new["macro_f1"]), abs(always["macro_f1"] - static["macro_f1"])
                gaps.setdefault(kind, []).append(gap)
                static_gaps.setdefault(kind, []).append(static_gap)
                shares.append(new["alarm_share"])
                tables["G10_RUNS"].append(dict(test_set=name, model=kind, seed=seed, gap=gap, static_gap=static_gap, alarm_share=new["alarm_share"],
                                               macro_f1=new["macro_f1"], always=always["macro_f1"], static=static["macro_f1"],
                                               events=new["events"], events_caught=new["events_caught"]))
        passed["G10"] = ([bool(np.mean(gaps[k]) <= .01) for k in KINDS] + [bool(shares and np.mean(shares) <= .5)]
                         + [bool(np.mean(static_gaps[k]) > .01) for k in KINDS])
        result[name] = {g: dict(status="CONFIRMED" if v and all(v) else "NOT_CONFIRMED", passed=int(sum(v)), of=len(v)) for g, v in passed.items()}
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{key}.csv", index=False)
    return {g: dict(status=score.both([r[g]["status"] for r in result.values()])) for g in ("G6", "G8", "G10")} | dict(test_sets=result)


def experiment(table, labels, folder, cache, seeds, resamples=500, repeats=5, wait=True, workers=2):
    """table: ts, primitives, group. labels(rows) -> (y, family). folder must be new."""
    folder.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    pool, strict, audit = score.split(table)
    test = np.setdiff1d(np.arange(len(table)), pool)
    y, family = np.full(len(table), -1), np.full(len(table), "", dtype="U64")
    y[pool], family[pool] = labels(pool)  # pool labels only
    position = (table.ts.rank(method="first").to_numpy() - 1) / len(table)  # one time line for the whole dataset
    np.savez(cache / "target.npz", p=table[data.PRIMITIVES].to_numpy(float), y=y, family=family, position=position, pool=pool, test=test)
    for name in SOURCES[:3]:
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
    jobs += [("g10", cache, folder, k, s) for k in KINDS for s in seeds]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(run_job, jobs))
    timing(cache, folder, seeds, repeats, wait)
    saved = sorted(folder.glob("*.npz")) + [folder / "G6_TIMING.csv"]
    (folder / "PREDICTION_MANIFEST.json").write_text(json.dumps({f.name: score.digest(f) for f in saved}, indent=1))

    yt, _ = labels(test)  # first and only use of the test labels, after every prediction is saved
    result = judge(iot_run.target(cache), folder, seeds, np.asarray(yt), np.flatnonzero(np.isin(test, strict)), resamples)
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=lambda v: v.item()))
    print(json.dumps(result, indent=1, default=lambda v: v.item()))


def locked_files():
    code = [ROOT / p for p in ("scripts/gap_round3/score_toniot.py", "scripts/gap_round3/toniot.py", "scripts/external_iot23/run.py",
                               "scripts/external_iot23/develop.py", "scripts/external_iot23/audit.py", "src/xids/external/iot23.py", "src/xids/external/score.py",
                               "src/xids/external/nidd.py", "src/xids/data.py", "src/xids/features.py", "src/xids/models.py", "src/xids/robust.py", "src/xids/explain.py",
                               "src/xids/recovery/adaptation.py", "src/xids/recovery/calibration.py", "src/xids/recovery/drift_policy.py",
                               "src/xids/recovery/feature_alignment.py", "scripts/run_xids_final.py", "scripts/run_xids_completion.py",
                               "scripts/run_xids_improve.py", "configs/xids.yaml", "configs/xids_final.yaml")]
    pools = [data.POOL / f"{s}{t}" for s in ("cic", "unsw") for t in (".parquet", "_y.npy")]
    nidd = [ROOT / "results/final_gap_campaign/nidd_flows_20261225/features.parquet", ROOT / "Data_sets/5G-NIDD/BTS1_BTS2_fields_preserved.zip"]
    return [PROTOCOL, FEATURE_FILE, ARCHIVE, IOT_SAMPLE, *code, *pools, *nidd]


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "rehearse":
        from run_xids_final import dev_labels
        from src.xids.recovery.partitions import mask
        rows = np.sort(np.random.default_rng(5).choice(np.flatnonzero(mask("cic", "inner")), 60000, replace=False))
        d = pd.read_parquet(data.POOL / "cic.parquet", columns=data.PRIMITIVES + ["group", "time"]).iloc[rows].reset_index(drop=True)
        d["ts"] = d.time.astype("int64")
        yd = dev_labels("cic")[rows]
        experiment(d, lambda r: (yd[r], np.where(yd[r] == 1, "attack", "-")), Path(sys.argv[2]), Path(sys.argv[3]), [11], 50, 1, False)
    elif step == "lock":
        score.write_lock(LOCK, locked_files())
        print("locked", len(score.check_lock(LOCK)), "files")
    elif step == "run":
        score.check_lock(LOCK)
        table = pd.read_parquet(FEATURE_FILE)

        def read_labels(rows):
            got = toniot.labels(ARCHIVE, table.iloc[rows][["capture", "uid"]])
            return got.y.to_numpy(int), got.family.to_numpy(str)

        experiment(table, read_labels, OUT, Path(sys.argv[2]), SEEDS)
    else:
        raise SystemExit(__doc__)
