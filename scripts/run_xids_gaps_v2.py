"""G3 safety margin, G6 faster risk scoring and G2 fusion-vs-uncertainty, on top of the locked gap models.

All are method changes only: the official pass marks in configs/xids_gaps.yaml are unchanged.

    python scripts/run_xids_gaps_v2.py margin    # G3: stricter internal target, tested on fresh flows
    python scripts/run_xids_gaps_v2.py fast      # G6: one-signal risk score, timed the same way as cost()
    python scripts/run_xids_gaps_v2.py g2        # G2: fused score vs uncertainty alone, not the fit-time best
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from run_xids import load  # noqa: E402
from run_xids_gaps import GAPS, OUT, names  # noqa: E402
from src.utils.label_vault import SealedLabels  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.risk import aurc, fit_policy, policy_rows  # noqa: E402

V2 = yaml.safe_load((ROOT / "configs/xids_gaps_v2.yaml").read_text(encoding="utf-8"))
GLOCK = OUT / "lock.json"
FEWSHOT = data.OUT / "fewshot"
WITHIN = {"cic": "E01", "unsw": "E02"}


def _labels(name):
    return SealedLabels(data.POOL / f"{name}_y.npy", name=name)


def margin():
    """G3: refit the abstention limit with a stricter internal miss-rate target; evaluate on fresh flows."""
    a, m = GAPS["abstention"], V2["abstention_margin"]
    rows = []
    for source in data.config()["datasets"]:
        exp = WITHIN[source]
        fresh_pool = np.load(FEWSHOT / f"{source}_fresh_rows.npy")
        flows = data.flows(source)
        for seed in data.config()["seeds"]:
            bundle, chosen = load(source, seed)
            cal_rows = policy_rows(source, seed, a["policy_rows"])
            y_cal = _labels(source).open(GLOCK)[cal_rows].astype(int)
            rng = np.random.default_rng([seed, 55])
            eval_rows = np.sort(rng.choice(fresh_pool, min(m["test_flows"], len(fresh_pool)), replace=False))
            locked_test = data.partitions(source, seed)["test"]
            eval_sets = {"fresh": (eval_rows, _labels(source).open(GLOCK)[eval_rows].astype(int)),
                        "locked_test": (locked_test, _labels(source).open(GLOCK)[locked_test].astype(int))}
            for role, name in names(chosen).items():
                saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
                rm, d = saved["model"], bundle[name]
                h_cal = d.predict(features(flows[cal_rows]))
                r_cal = rm.risk(rm.signals(features(flows[cal_rows])))
                new_limit = fit_policy(r_cal, y_cal, h_cal, {**a, "maximum_miss_rate": m["safety_target_miss_rate"]})

                for set_name, (set_rows, y_eval) in eval_sets.items():
                    x_eval = features(flows[set_rows])
                    h_eval, r_eval = d.predict(x_eval), rm.risk(rm.signals(x_eval))
                    for label, limit in (("original", saved["limit"]), ("margin", new_limit)):
                        accept = np.zeros(len(y_eval), bool) if limit is None else r_eval <= limit
                        miss = float((h_eval[accept & (y_eval == 1)] == 0).mean()) if (accept & (y_eval == 1)).any() else np.nan
                        alarm = float((h_eval[accept & (y_eval == 0)] == 1).mean()) if (accept & (y_eval == 0)).any() else np.nan
                        met = bool(limit is not None and miss <= a["maximum_miss_rate"] and alarm <= a["maximum_false_alarm_rate"]
                                   and accept.mean() >= a["minimum_coverage"])
                        rows.append(dict(experiment=exp, source=source, seed=seed, detector=role, model=name, eval_set=set_name,
                                         policy=label, limit=limit, accepted=limit is not None, coverage=float(accept.mean()),
                                         miss_rate=miss, false_alarm_rate=alarm, limits_met=met))
                print(exp, seed, role, "orig_limit", saved["limit"], "margin_limit", new_limit, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "abstention_margin.csv", index=False)
    for set_name in ("fresh", "locked_test"):
        for policy in ("original", "margin"):
            sub = df[(df.eval_set == set_name) & (df.policy == policy)]
            broken = sub[sub.accepted & ~sub.limits_met]
            print(f"\n{set_name}/{policy}: accepted {int(sub.accepted.sum())} of {len(sub)}, broke a limit in {len(broken)} accepted runs"
                  + (f" ({', '.join(f'{r.detector}/{r.source}/seed{r.seed}:{r.miss_rate:.3f}' for r in broken.itertuples())})" if len(broken) else ""))


def g2():
    """G2: is the fused score clearly better at ranking wrong decisions than uncertainty alone?

    The original fusion.csv compares the fused score against whichever single signal looked best on source
    data at fit time (best_single): fused was clearly better in 9 of 24 runs, clearly worse in 15. This
    reruns the same evaluation and bootstrap, but always against uncertainty alone (G6's fast_risk signal),
    since novelty and disagreement rely on a neighbour lookup and baseline committee that may generalize
    poorly under cross-dataset shift and drag the fused score down with them.
    """
    cfg, rows = data.config(), []
    for exp, (source, target) in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            bundle, chosen = load(source, seed)
            test = data.partitions(target, seed)["test"]
            x = features(data.flows(target)[test])
            y = _labels(target).open(GLOCK)[test].astype(int)
            for role, name in names(chosen).items():
                saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
                m, d = saved["model"], bundle[name]
                s, h = m.signals(x), d.predict(x)
                wrong, r, uncertainty = (h != y).astype(int), m.risk(s), s[:, 0]
                rng, gaps = np.random.default_rng(seed), []
                for _ in range(GAPS["risk"]["bootstrap"]):
                    w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                    gaps.append(aurc(r, wrong, weight=w) - aurc(uncertainty, wrong, weight=w))
                rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, error=wrong.mean(),
                                 aurc_fused=aurc(r, wrong), aurc_uncertainty=aurc(uncertainty, wrong),
                                 ci95_low=np.quantile(gaps, .025), ci95_high=np.quantile(gaps, .975)))
            print("g2", exp, seed, flush=True)
    df = pd.DataFrame(rows)
    df["better"], df["worse"] = df.ci95_high < 0, df.ci95_low > 0
    df.to_csv(OUT / "fusion_uncertainty.csv", index=False)
    print(f"\nfused vs uncertainty alone: clearly better in {int(df.better.sum())} of {len(df)}, "
          f"clearly worse in {int(df.worse.sum())} (was 9 better / 15 worse vs the fit-time best single signal)")


def fast():
    """G6: time the same cost test, triggering on the one-signal fast score instead of the fused score."""
    cfg, c = data.config(), GAPS["cost"]
    rows = []
    for exp, (source, target) in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            bundle, chosen = load(source, seed)
            test = data.partitions(target, seed)["test"]
            pick = np.sort(np.random.default_rng(seed).choice(test, c["flows"], replace=False))
            x = features(data.flows(target)[pick])
            y = _labels(target).open(GLOCK)[pick].astype(int)
            background = features(data.flows(source)[np.random.default_rng(seed).choice(data.partitions(source, seed)["train"], 200, replace=False)])
            cal_rows = policy_rows(source, seed, GAPS["abstention"]["policy_rows"])
            x_cal = features(data.flows(source)[cal_rows])
            for role, name in names(chosen).items():
                saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
                rm, d = saved["model"], bundle[name]
                fast_trigger = float(np.quantile(rm.fast_risk(x_cal), c["trigger_quantile"]))
                explain = lambda v: shapley(d.margin, v, background, 20, seed)[0]

                def everything():
                    return explain(x), np.arange(len(x))

                def triggered():
                    wanted = np.flatnonzero((d.predict(x) == 1) | (rm.fast_risk(x) > fast_trigger))
                    unique, inverse = np.unique(x[wanted], axis=0, return_inverse=True)
                    return (explain(unique)[inverse.ravel()] if len(wanted) else np.empty((0, x.shape[1]))), wanted

                took = {}
                for label, f in (("all", everything), ("triggered", triggered)):
                    times = []
                    for _ in range(c["repeats"]):
                        start = time.perf_counter()
                        _, index = f()
                        times.append(time.perf_counter() - start)
                    took[label] = (float(np.median(times)), index)
                wrong, wanted = d.predict(x) != y, took["triggered"][1]
                rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, seconds_all=took["all"][0],
                                 seconds_triggered=took["triggered"][0], time_saved=1 - took["triggered"][0] / took["all"][0],
                                 explained_share=len(wanted) / len(x),
                                 errors_explained=float(np.isin(np.flatnonzero(wrong), wanted).mean()) if wrong.any() else np.nan))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    m = GAPS["cost"]
    df["passed"] = (df.time_saved >= m["minimum_time_saved"]) & ~(df.errors_explained < m["minimum_errors_explained"])
    df.to_csv(OUT / "cost_fast.csv", index=False)
    print(f"\nfast risk score: {int(df.passed.sum())} of {len(df)} runs pass (was 3 of 24 with the fused score)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["margin", "fast", "g2"])
    a = p.parse_args()
    {"margin": margin, "fast": fast, "g2": g2}[a.stage]()
