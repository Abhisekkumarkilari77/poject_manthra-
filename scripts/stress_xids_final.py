"""Exploratory check of G9, written after the holdout was opened: a denser attack than the one used in training.

    python scripts/stress_xids_final.py    # writes results/xids/final/exploratory_grid_attack.csv

For every flow it tries a 10 x 10 x 10 grid of slowing, added packets and padding, including the largest allowed values.
It cannot change the frozen G9 verdict.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LEVELS = np.linspace(0, 1, 10)


def grid(p, strength):
    """Yield valid copies of all flows for every grid point. Same limits as features.perturb."""
    size = np.divide(p[:, 3], p[:, 1], out=np.zeros(len(p)), where=p[:, 1] > 0)
    for t in LEVELS:
        for k in LEVELS:
            for b in LEVELS:
                q = p.copy()
                q[:, 0] = p[:, 0] * strength ** t + (strength ** t - 1) * 0.01
                extra = np.where(p[:, 1] > 0, np.floor(p[:, 1] * (strength ** k - 1) + (k == 1)), 0)
                q[:, 1] = p[:, 1] + extra
                new = np.minimum(size * strength ** b, np.maximum(size, 1500))
                q[:, 3] = np.where(p[:, 1] > 0, np.maximum(np.floor(new * q[:, 1]), p[:, 3] + 46 * extra), p[:, 3])
                yield q


def one(job):
    import torch
    torch.set_num_threads(1)
    from src.xids import data
    from src.xids.features import features, valid_change
    from src.xids.final import CFG, OUT, attack_flows, final_labels, rows
    exp, name, seed = job
    chosen = json.loads((OUT / "frozen.json").read_text())["selected"]
    bundle = joblib.load(OUT / f"models_{name}_{seed}.joblib")
    p = attack_flows(name, rows(name, seed)["final"], final_labels(name), seed)
    s = CFG["g9"]["attack"]["strength"]
    names = ["net_base", "net_full", "net_full_long", chosen["g9"], chosen["g11"], "lightgbm", "monotone_lgbm"]
    lowest = {n: bundle[n].probability(features(p)) for n in names}
    found = {n: lowest[n] >= bundle[n].threshold for n in names}
    for q in grid(p, s):
        assert valid_change(p, q, s).all()
        x = features(q)
        for n in names:
            lowest[n] = np.minimum(lowest[n], bundle[n].probability(x))
    return [dict(experiment=exp, seed=seed, model=n, recall_before=found[n].mean(), recall_after_grid=(lowest[n] >= bundle[n].threshold).mean()) for n in names]


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        t = pd.DataFrame([r for o in pool.map(one, [(e, n, s) for s in (11, 22, 42, 101, 202, 303) for e, n in (("E01", "cic"), ("E02", "unsw"))]) for r in o])
    t.to_csv(ROOT / "results/xids/final/exploratory_grid_attack.csv", index=False)
    print(t.pivot_table(index="model", columns="experiment", values="recall_after_grid", aggfunc=["mean", "min"]).round(3).to_string())
