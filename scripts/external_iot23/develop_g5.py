"""Addendum to develop.py: the two flag limits of G5, with the flag threshold set on the 500 labelled flows only.

    python scripts/external_iot23/develop_g5.py <existing development folder> <cache folder of develop.py>
"""
from __future__ import annotations

import sys
from pathlib import Path

from develop import BUDGET, NETWORKS, SEEDS, FewLabel, cal, features, load, np, pd, pick
from run_xids_improve import flag_metrics, flag_threshold  # noqa: E402

folder, cache = Path(sys.argv[1]), Path(sys.argv[2])
sets = {n: load(cache, n) for n in NETWORKS}
rows, shares = [], []
for target in NETWORKS:
    for seed in SEEDS:
        sources = [n for n in NETWORKS if n != target]
        xs, ys = [], []
        for i, n in enumerate(sources):
            p, y, train, _ = sets[n]
            r = pick(train, 20000, seed, i, 1)[:5000]
            xs.append(features(p[r]))
            ys.append(y[r])
        p, y, train, test = sets[target]
        ev, lab = pick(test, 20000, seed, 2), pick(train, BUDGET, seed, 3)
        xl, yl, xe, ye = features(p[lab]), y[lab], features(p[ev]), y[ev]
        m = FewLabel("ensemble", seed).fit(xl, yl, np.concatenate(xs), np.concatenate(ys))
        s, cut = m.score(xe), cal.threshold(m.oof[yl == 0], "quantile", .04)
        ent = lambda v: -(np.clip(v, 1e-6, 1 - 1e-6) * np.log(np.clip(v, 1e-6, 1 - 1e-6)) + np.clip(1 - v, 1e-6, 1) * np.log(np.clip(1 - v, 1e-6, 1)))
        wrong, owrong = (s >= cut) != ye, (m.oof >= cut) != yl
        t = flag_threshold(ent(m.oof), pd.Series(owrong), 0.20)
        rows.append(dict(target=target, seed=seed, labelled_errors=int(owrong.sum()), **flag_metrics(ent(s), pd.Series(wrong), t)))
        v = ent(s)
        for share in (0.20, 0.25, 0.30):  # no label sets this rule: flag the given share of the new network's flows, by entropy
            top = np.zeros(len(v), bool)
            top[np.argsort(-v, kind="stable")[: int(share * len(v))]] = True
            shares.append(dict(target=target, seed=seed, share=share, error_recall=float(top[wrong].mean()), correct_flag_rate=float(top[~wrong].mean())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(folder / "g5_flags.csv", index=False)
t = pd.DataFrame(shares)
t.to_csv(folder / "g5_shares.csv", index=False)
t["passes"] = (t.error_recall >= 0.8) & (t.correct_flag_rate <= 0.2)
print(t.groupby("share").agg(passes=("passes", "sum"), recall_min=("error_recall", "min"), flag_max=("correct_flag_rate", "max")).to_string())
print(t[~t.passes].to_string(index=False))
