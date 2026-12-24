"""G6 step 1: where does the trigger's explained share come from? Predicted attacks, high risk, or both.
Same flows, same source calibration and same risk threshold as run_xids_gaps_v2.fast(). No explanations are computed here.

    python scripts/diagnose_g6_trigger.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from run_xids import load  # noqa: E402
from run_xids_gaps import GAPS, OUT, names  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.risk import policy_rows  # noqa: E402


def main():
    cfg, c = data.config(), GAPS["cost"]
    rows = []
    for exp, (source, target) in cfg["experiments"].items():
        for seed in cfg["seeds"]:
            bundle, chosen = load(source, seed)
            test = data.partitions(target, seed)["test"]
            pick = np.sort(np.random.default_rng(seed).choice(test, c["flows"], replace=False))
            x = features(data.flows(target)[pick])
            cal = features(data.flows(source)[policy_rows(source, seed, GAPS["abstention"]["policy_rows"])])
            for role, name in names(chosen).items():
                rm, d = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")["model"], bundle[name]
                trig = float(np.quantile(rm.fast_risk(cal), c["trigger_quantile"]))
                pred = d.predict(x) == 1
                risk = rm.fast_risk(x) > trig
                rows.append(dict(experiment=exp, seed=seed, detector=role, model=name,
                                 source_cal_risk_share=float((rm.fast_risk(cal) > trig).mean()),
                                 predicted_attack_share=float(pred.mean()), high_risk_share=float(risk.mean()),
                                 union_share=float((pred | risk).mean()),
                                 risk_only_share=float((risk & ~pred).mean())))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "g6_trigger_diagnosis.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
