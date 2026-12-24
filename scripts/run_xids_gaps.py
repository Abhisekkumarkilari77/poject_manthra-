"""Gaps G2, G3, G4, G6 and G7 of the two-dataset study.

    python scripts/run_xids_gaps.py fit --source cic --seed 11   # source flows only
    python scripts/run_xids_gaps.py lock
    python scripts/run_xids_gaps.py evaluate --seed 11           # G2, G3, G4
    python scripts/run_xids_gaps.py cost                         # G6, run alone because it measures time
    python scripts/run_xids_gaps.py provenance                   # G7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version

import joblib
import yaml

from run_xids import MODELS, ROOT, data, features, labels, load, metrics, np, pd  # noqa: E402

from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from src.utils.label_vault import assert_disjoint, file_sha256, write_lock  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.features import sensor_error  # noqa: E402
from src.xids.risk import SIGNALS, RiskModel, aurc, data_folds, fit_fusion, fit_policy, fold_models, policy_rows  # noqa: E402

GAPS = yaml.safe_load((ROOT / "configs/xids_gaps.yaml").read_text(encoding="utf-8"))
OUT = data.OUT / "gaps"
LOCK = OUT / "lock.json"


def names(chosen):
    return {"chosen_proposed": chosen["proposed"], "chosen_baseline": chosen["baseline"]}


def fit(source, seed):
    OUT.mkdir(exist_ok=True)
    cfg, (bundle, chosen), flows = data.config(), load(source, seed), data.flows(source)
    y = np.load(data.POOL / f"{source}_y.npy").astype(int)
    family = pd.read_parquet(data.POOL / f"{source}_family.parquet").family.to_numpy()
    parts = data.partitions(source, seed)
    tr, va, fresh = parts["train"], parts["validation"], policy_rows(source, seed, GAPS["abstention"]["policy_rows"])
    rng, k = np.random.default_rng(seed), GAPS["risk"]
    fold = data_folds(family[tr])
    size = min(k["reference_rows"], len(tr) // 2)
    xv, xf = features(flows[va]), features(flows[fresh])
    for role, name in names(chosen).items():
        others = [n for n in cfg["baselines"] if n != name]
        model = RiskModel(bundle[name], [bundle[n] for n in others], features(flows[rng.choice(tr, size, replace=False)]), k["neighbours"], seed).anchor(xv)
        signals, wrong, single = [], [], []
        for f in range(3):  # imitate shift inside the source: attack families the models never saw
            held = fold == f
            refit = fold_models(bundle, name, flows[tr], y[tr], family[tr], held, flows[va], y[va], family[va], cfg, seed)
            m = RiskModel(refit[name], [refit[n] for n in others], features(flows[rng.choice(tr[~held], size, replace=False)]), k["neighbours"], seed).anchor(xv)
            x = features(flows[tr[held]])
            s, w = m.signals(x), (refit[name].predict(x) != y[tr[held]]).astype(int)
            signals.append(s), wrong.append(w), single.append([aurc(v, w) for v in s.T])
        model.weights = fit_fusion(np.vstack(signals), np.concatenate(wrong))
        sf, h = model.signals(xf), bundle[name].predict(xf)
        r = model.risk(sf)
        limit = fit_policy(r, y[fresh], h, GAPS["abstention"])
        trigger = float(np.quantile(r, GAPS["cost"]["trigger_quantile"]))
        best = SIGNALS[int(np.argmin(np.mean(single, axis=0)))]
        joblib.dump(dict(model=model, limit=limit, trigger=trigger, best_single=best), OUT / f"{role}_{source}_{seed}.joblib", compress=3)
        info = dict(source=source, seed=seed, detector=role, model=name, **dict(zip(SIGNALS, model.weights.round(4).tolist())), best_single=best,
                    limit=limit, source_coverage=None if limit is None else float((r <= limit).mean()), trigger=trigger)
        (OUT / f"{role}_{source}_{seed}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(info, flush=True)


def lock():
    cfg = data.config()
    files = [OUT / f"{r}_{s}_{k}{e}" for r in GAPS["detectors"] for s in cfg["datasets"] for k in cfg["seeds"] for e in (".joblib", ".json")]
    write_lock(LOCK, [labels(s) for s in cfg["datasets"]], [f.relative_to(ROOT) for f in files] + ["configs/xids_gaps.yaml"])


def evaluate(seed):
    cfg, fusion, policy, sensor = data.config(), [], [], []
    a = GAPS["abstention"]
    for exp, (source, target) in cfg["experiments"].items():
        bundle, chosen = load(source, seed)
        test = data.partitions(target, seed)["test"]
        flows = data.flows(target)[test]
        x, y = features(flows), labels(target).open(LOCK)[test].astype(int)
        for role, name in names(chosen).items():
            saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
            m, d = saved["model"], bundle[name]
            s, h = m.signals(x), d.predict(x)
            wrong, r = (h != y).astype(int), m.risk(s)
            scores = {**dict(zip(SIGNALS, s.T)), "equal_weights": s.mean(1), "maximum": s.max(1), "fused": r}
            common = dict(experiment=exp, seed=seed, detector=role, model=name)
            area = {k: aurc(v, wrong) for k, v in scores.items()}
            rng, base = np.random.default_rng(seed), scores[saved["best_single"]]
            gaps = []
            for _ in range(GAPS["risk"]["bootstrap"]):
                w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                gaps.append(aurc(r, wrong, weight=w) - aurc(base, wrong, weight=w))
            fusion.append(dict(**common, error=wrong.mean(), **{"aurc_" + k: v for k, v in area.items()}, best_single=saved["best_single"],
                               difference=area["fused"] - area[saved["best_single"]], ci95_low=np.quantile(gaps, .025), ci95_high=np.quantile(gaps, .975),
                               error_auc_fused=roc_auc_score(wrong, r) if 0 < wrong.mean() < 1 else np.nan))
            share = m.novel_share(s, a["novelty_quantile"])
            reason = "source limits not reachable" if saved["limit"] is None else "too many unfamiliar flows" if share > a["maximum_novel_share"] else "accepted"
            accept = np.zeros(len(y), bool) if saved["limit"] is None else r <= saved["limit"]
            miss = float((h[accept & (y == 1)] == 0).mean()) if (accept & (y == 1)).any() else np.nan
            alarm = float((h[accept & (y == 0)] == 1).mean()) if (accept & (y == 0)).any() else np.nan
            met = bool(miss <= a["maximum_miss_rate"] and alarm <= a["maximum_false_alarm_rate"] and accept.mean() >= a["minimum_coverage"])
            policy.append(dict(**common, novel_share=share, verdict=reason, automatic=reason == "accepted", coverage=float(accept.mean()),
                               miss_rate=miss, false_alarm_rate=alarm, limits_met=met,
                               miss_rate_without_policy=float((h[y == 1] == 0).mean()), false_alarm_rate_without_policy=float((h[y == 0] == 1).mean())))
        c = GAPS["measurement"]
        conditions = {"timing": (c["timing_error"], 0)} | {f"loss_{int(100 * v)}": (0, v) for v in c["packet_loss"]} | {"combined": (c["timing_error"], max(c["packet_loss"]))}
        for condition, (timing, loss) in conditions.items():
            z = features(sensor_error(flows, timing, loss, np.random.default_rng([seed, 7])))
            for name in [*cfg["baselines"], "lightgbm_defended", "net_base", "net_full"]:
                before, after = bundle[name].predict(x), bundle[name].predict(z)
                f = [f1_score(y, v, average="macro") for v in (before, after)]
                sensor.append(dict(experiment=exp, seed=seed, model=name, condition=condition, changed_decisions=float((before != after).mean()),
                                   changed_attack_decisions=float((before != after)[y == 1].mean()), macro_f1_before=f[0], macro_f1_after=f[1]))
        print("gaps", exp, seed, flush=True)
    for name, rows in (("fusion", fusion), ("abstention", policy), ("measurement", sensor)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}_{seed}.csv", index=False)


def cost():
    """Saved after every run, so an interrupted test continues where it stopped."""
    cfg, c, path = data.config(), GAPS["cost"], OUT / "cost.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["experiment"], r["seed"], r["detector"]) for r in rows}
    for exp, (source, target) in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            bundle, chosen = load(source, seed)
            test = data.partitions(target, seed)["test"]
            pick = np.sort(np.random.default_rng(seed).choice(test, c["flows"], replace=False))
            x, y = features(data.flows(target)[pick]), labels(target).open(LOCK)[pick].astype(int)
            background = features(data.flows(source)[np.random.default_rng(seed).choice(data.partitions(source, seed)["train"], 200, replace=False)])
            for role, name in names(chosen).items():
                if (exp, seed, role) in done:
                    continue
                saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
                m, d = saved["model"], bundle[name]
                explain = lambda v: shapley(d.margin, v, background, 20, seed)[0]

                def everything():
                    return explain(x), np.arange(len(x))

                def triggered():
                    wanted = np.flatnonzero((d.predict(x) == 1) | (m.risk(m.signals(x)) > saved["trigger"]))
                    unique, inverse = np.unique(x[wanted], axis=0, return_inverse=True)  # cache: equal flows share one explanation
                    return (explain(unique)[inverse.ravel()] if len(wanted) else np.empty((0, x.shape[1]))), wanted

                took = {}
                for label, f in (("all", everything), ("triggered", triggered)):
                    times = []
                    for _ in range(c["repeats"]):
                        start = time.perf_counter()
                        phi, index = f()
                        times.append(time.perf_counter() - start)
                    took[label] = (float(np.median(times)), phi, index)
                wrong, wanted = d.predict(x) != y, took["triggered"][2]
                rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, seconds_all=took["all"][0], seconds_triggered=took["triggered"][0],
                                 time_saved=1 - took["triggered"][0] / took["all"][0], explained_share=len(wanted) / len(x),
                                 unique_share=len(np.unique(x[wanted], axis=0)) / max(len(wanted), 1),
                                 errors_explained=float(np.isin(np.flatnonzero(wrong), wanted).mean()) if wrong.any() else np.nan,
                                 largest_difference=float(np.abs(took["all"][1][wanted] - took["triggered"][1]).max()) if len(wanted) else 0.0))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def near_copies(flows, train, test):
    """Test flows whose packets, bytes and protocol equal a training flow and differ from it in duration only."""
    keys = pd.util.hash_pandas_object(pd.DataFrame(flows[:, 1:]), index=False).to_numpy()
    return np.isin(keys[test], keys[train])


def provenance():
    cfg, record, checks, copies = data.config(), {}, [], []
    record["raw"] = {"GeneratedLabelledFlows.zip": file_sha256(ROOT / "Data_sets/GeneratedLabelledFlows.zip")}
    members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
    with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:
        for i in range(1, 5):
            (m,) = [v for v in members if v["verified"] and v["member"].endswith(f"/UNSW-NB15_{i}.csv")]
            f.seek(m["offset"])
            record["raw"][f"UNSW-NB15_{i}.csv"] = hashlib.sha256(f.read(m["bytes"])).hexdigest()
    record["tables"] = {f"{n}{e}": file_sha256(data.POOL / f"{n}{e}") for n in cfg["datasets"] for e in (".parquet", "_y.npy")}
    record["partitions"] = {}
    for n in cfg["datasets"]:
        group = pd.read_parquet(data.POOL / f"{n}.parquet", columns=["group"]).group.to_numpy()
        flows = data.flows(n)
        for seed in cfg["seeds"]:
            parts = data.partitions(n, seed)
            assert_disjoint({k: group[v] for k, v in parts.items()} | {"none": group[:0]})
            assert not np.isin(group[policy_rows(n, seed, GAPS["abstention"]["policy_rows"])], group[parts["test"]]).any()
            record["partitions"][f"{n}_{seed}"] = {k: digest(v) for k, v in parts.items()}
            exp = {"cic": "E01", "unsw": "E02"}[n]
            z, near = np.load(data.OUT / f"predictions_{exp}_{seed}.npz"), near_copies(flows, parts["train"], parts["test"])
            name = json.loads((MODELS / f"{n}_{seed}.json").read_text())["baseline"]
            copies.append(dict(dataset=n, seed=seed, model=name, near_copy_share=near.mean(), macro_f1_all=f1_score(z["y"], z[name], average="macro"),
                               macro_f1_without_near_copies=f1_score(z["y"][~near], z[name][~near], average="macro")))
    for seed in cfg["seeds"]:
        e = pd.read_csv(data.OUT / f"evaluation_{seed}.csv").query("protocol == 'source_only'")
        for r in e.itertuples():
            z = np.load(data.OUT / f"predictions_{r.experiment}_{seed}.npz")
            same_rows = digest(z["rows"].astype(np.int64)) == digest(data.partitions(r.target, seed)["test"].astype(np.int64))
            checks.append(same_rows and abs(f1_score(z["y"], z[r.model], average="macro") - r.macro_f1) < 1e-9)
    for path in (data.OUT / "lock.json", LOCK):
        for f, h in json.loads(path.read_text())["outputs"].items():
            assert file_sha256(ROOT / f) == h, f
    record["results"] = {p.relative_to(data.OUT).as_posix(): file_sha256(p) for p in sorted([*data.OUT.glob("*.csv"), *data.OUT.glob("*.npz"), *OUT.glob("*.csv")])
                         if p.name != "near_copies.csv"}
    record["checks"] = dict(partitions_without_shared_groups=6, locks_unchanged=2, scores_recomputed=int(sum(checks)), scores_total=len(checks))
    record["software"] = dict(python=platform.python_version(), commit=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
                              **{p: version(p) for p in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "torch")})
    (OUT / "provenance.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    pd.DataFrame(copies).to_csv(OUT / "near_copies.csv", index=False)
    print(record["checks"], "\n", pd.DataFrame(copies).round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "lock", "evaluate", "cost", "provenance"])
    p.add_argument("--source")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    {"fit": lambda: fit(a.source, a.seed), "evaluate": lambda: evaluate(a.seed)}.get(a.stage, {"lock": lock, "cost": cost, "provenance": provenance}.get(a.stage))()
