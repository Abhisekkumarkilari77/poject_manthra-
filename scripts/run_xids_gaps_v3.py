"""G6 method v3: cost test with the 'union' control rule and the 'and' rule from configs/xids_gaps_v4_g6.yaml.

    python scripts/run_xids_gaps_v3.py cost
"""
from __future__ import annotations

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
from run_xids_gaps_v2 import _labels, GLOCK  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.risk import policy_rows  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/xids_gaps_v4_g6.yaml").read_text(encoding="utf-8"))


def trigger_mask(rule, pred, risk, risk95=None):
    if rule == "union95":
        return pred | risk95
    return (pred | risk) if rule == "union" else (pred & risk)


def cost():
    cfg, rows = data.config(), []
    for exp, (source, target) in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            bundle, chosen = load(source, seed)
            test = data.partitions(target, seed)["test"]
            pick = np.sort(np.random.default_rng(seed).choice(test, CFG["flows"], replace=False))
            x = features(data.flows(target)[pick])
            y = _labels(target).open(GLOCK)[pick].astype(int)
            background = features(data.flows(source)[np.random.default_rng(seed).choice(data.partitions(source, seed)["train"], 200, replace=False)])
            cal = features(data.flows(source)[policy_rows(source, seed, GAPS["abstention"]["policy_rows"])])
            for role, name in names(chosen).items():
                rm, d = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")["model"], bundle[name]
                trig = float(np.quantile(rm.fast_risk(cal), CFG["trigger_quantile"]))
                explain = lambda v: shapley(d.margin, v, background, 20, seed)[0]
                pred = d.predict(x) == 1
                risk = rm.fast_risk(x) > trig
                risk95 = rm.fast_risk(x) > float(np.quantile(rm.fast_risk(cal), 0.95))
                wrong = d.predict(x) != y

                def everything():
                    return explain(x)

                took = {}
                for label, f in [("all", everything)] + [
                    (rule, (lambda rule=rule: _triggered(rule, x, pred, risk, risk95, explain))) for rule in CFG["rules"]]:
                    times = []
                    for _ in range(CFG["repeats"]):
                        start = time.perf_counter()
                        f()
                        times.append(time.perf_counter() - start)
                    took[label] = float(np.median(times))

                for rule in CFG["rules"]:
                    wanted = np.flatnonzero(trigger_mask(rule, pred, risk, risk95))
                    rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, rule=rule,
                                     seconds_all=took["all"], seconds_triggered=took[rule],
                                     time_saved=1 - took[rule] / took["all"], explained_share=len(wanted) / len(x),
                                     errors_explained=float(np.isin(np.flatnonzero(wrong), wanted).mean()) if wrong.any() else np.nan))
                    print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["passed"] = (df.time_saved >= CFG["minimum_time_saved"]) & (df.errors_explained >= CFG["minimum_errors_explained"])
    df.to_csv(OUT / ("cost_v4.csv" if "union95" in CFG["rules"] else "cost_v3.csv"), index=False)
    print(df.round(3).to_string(index=False))


def _triggered(rule, x, pred, risk, risk95, explain):
    wanted = np.flatnonzero(trigger_mask(rule, pred, risk, risk95))
    if not len(wanted):
        return np.empty((0, x.shape[1]))
    unique, inverse = np.unique(x[wanted], axis=0, return_inverse=True)
    return explain(unique)[inverse.ravel()]




def g2_novelty(seeds=None, out_name="fusion_novelty.csv"):
    """G2 (declared in configs/xids_gaps_v4.yaml): fused risk vs novelty alone, same bootstrap as the locked G2 test."""
    from src.xids.risk import aurc
    cfg, rows = data.config(), []
    if seeds is not None:
        cfg = {**cfg, "seeds": seeds}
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
                wrong, r, novelty = (h != y).astype(int), m.risk(s), s[:, 1]
                rng, gaps = np.random.default_rng(seed), []
                for _ in range(GAPS["risk"]["bootstrap"]):
                    w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
                    gaps.append(aurc(r, wrong, weight=w) - aurc(novelty, wrong, weight=w))
                rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, error=wrong.mean(),
                                 aurc_fused=aurc(r, wrong), aurc_novelty=aurc(novelty, wrong),
                                 ci95_low=np.quantile(gaps, .025), ci95_high=np.quantile(gaps, .975)))
            print("g2_novelty", exp, seed, flush=True)
    df = pd.DataFrame(rows)
    df["better"] = df.ci95_high < 0
    df["passed"] = df.better
    df.to_csv(OUT / out_name, index=False)
    per = df.groupby("detector").better.sum()
    print(df.round(4).to_string(index=False))
    print("runs clearly better than novelty alone, per detector:", per.to_dict())
    print("OVERALL:", "PASS" if (per >= 9).all() and (df.groupby("detector").size() == 12).all() else "FAIL")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "cost"
    if stage == "g2confirm":
        confirm = yaml.safe_load((ROOT / "configs/xids_confirm.yaml").read_text(encoding="utf-8"))
        g2_novelty(seeds=confirm["seeds"], out_name="fusion_novelty_confirm.csv")
    else:
        {"cost": cost, "g2novelty": g2_novelty}[stage]()
