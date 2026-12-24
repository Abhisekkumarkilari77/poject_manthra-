"""G6 method v3: cost test with the 'union' control rule and the 'and' rule from configs/xids_gaps_v3.yaml.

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

CFG = yaml.safe_load((ROOT / "configs/xids_gaps_v3.yaml").read_text(encoding="utf-8"))


def trigger_mask(rule, pred, risk):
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
                wrong = d.predict(x) != y

                def everything():
                    return explain(x)

                took = {}
                for label, f in [("all", everything)] + [
                    (rule, (lambda rule=rule: _triggered(rule, x, pred, risk, explain))) for rule in CFG["rules"]]:
                    times = []
                    for _ in range(CFG["repeats"]):
                        start = time.perf_counter()
                        f()
                        times.append(time.perf_counter() - start)
                    took[label] = float(np.median(times))

                for rule in CFG["rules"]:
                    wanted = np.flatnonzero(trigger_mask(rule, pred, risk))
                    rows.append(dict(experiment=exp, seed=seed, detector=role, model=name, rule=rule,
                                     seconds_all=took["all"], seconds_triggered=took[rule],
                                     time_saved=1 - took[rule] / took["all"], explained_share=len(wanted) / len(x),
                                     errors_explained=float(np.isin(np.flatnonzero(wrong), wanted).mean()) if wrong.any() else np.nan))
                    print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["passed"] = (df.time_saved >= CFG["minimum_time_saved"]) & (df.errors_explained >= CFG["minimum_errors_explained"])
    df.to_csv(OUT / "cost_v3.csv", index=False)
    print(df.round(3).to_string(index=False))


def _triggered(rule, x, pred, risk, explain):
    wanted = np.flatnonzero(trigger_mask(rule, pred, risk))
    if not len(wanted):
        return np.empty((0, x.shape[1]))
    unique, inverse = np.unique(x[wanted], axis=0, return_inverse=True)
    return explain(unique)[inverse.ravel()]


if __name__ == "__main__":
    cost()
