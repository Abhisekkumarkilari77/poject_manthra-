"""Test G2 on seeds 33, 55 and 77 against the comparator named in the locked mark (best single signal on source).

    python scripts/audit_g2_comparator.py    # writes results/xids/gaps/fusion_confirm_locked_rule.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def one(job):
    import torch
    torch.set_num_threads(1)
    from run_xids import data, features, load
    from run_xids_gaps import OUT, names
    from src.xids.risk import SIGNALS, aurc
    exp, source, target, seed = job
    bundle, chosen = load(source, seed)
    test = data.partitions(target, seed)["test"]
    x, y = features(data.flows(target)[test]), np.load(data.POOL / f"{target}_y.npy")[test]
    out = []
    for role, name in names(chosen).items():
        saved = joblib.load(OUT / f"{role}_{source}_{seed}.joblib")
        s = saved["model"].signals(x)
        wrong, r, best = (bundle[name].predict(x) != y).astype(int), saved["model"].risk(s), SIGNALS.index(saved["best_single"])
        rng, gaps = np.random.default_rng(seed), []
        for _ in range(200):
            w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y))
            fused = aurc(r, wrong, weight=w)
            gaps.append([fused - aurc(s[:, j], wrong, weight=w) for j in (best, 0)])
        low, high = np.quantile(gaps, [.025, .975], axis=0)
        out.append(dict(experiment=exp, seed=seed, detector=role, best_single=saved["best_single"], difference=aurc(r, wrong) - aurc(s[:, best], wrong),
                        ci95_low=low[0], ci95_high=high[0], better_locked=high[0] < 0, worse_locked=low[0] > 0,
                        better_uncertainty=high[1] < 0, worse_uncertainty=low[1] > 0))
    return out


if __name__ == "__main__":
    pairs = dict(E01=("cic", "cic"), E02=("unsw", "unsw"), E03=("cic", "unsw"), E04=("unsw", "cic"))
    with ProcessPoolExecutor(2) as p:
        rows = [r for o in p.map(one, [(e, *v, s) for s in (33, 55, 77) for e, v in pairs.items()]) for r in o]
    t = pd.DataFrame(rows)
    t.to_csv(Path(__file__).resolve().parents[1] / "results/xids/gaps/fusion_confirm_locked_rule.csv", index=False)
    print(t.groupby("detector")[["better_locked", "worse_locked", "better_uncertainty", "worse_uncertainty"]].sum())
