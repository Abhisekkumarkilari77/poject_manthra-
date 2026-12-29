"""Written after the lock. Are false alarms the reverse direction of a running attack? Uses the answers; a diagnosis, not a result. usage: replies.py cic|unsw"""
import sys

import numpy as np
import pandas as pd

import study

name = sys.argv[1]
t = study.stream_of(name, study.DATA)
y, s, r = t["y"], t["sender"].astype(np.int64), t["receiver"].astype(np.int64)
minute = (t["start"] // 60).astype(np.int64)
minute -= minute.min() - 10
key = lambda a, b, m: (a * 100_000 + b) * 100_000 + m
assert max(s.max(), r.max(), minute.max()) < 99_000
attack = np.unique(key(s, r, minute)[y == 1])
near = lambda a, b: np.any([np.isin(key(a, b, minute + d), attack) for d in range(-5, 6)], axis=0)
reverse, same = near(r, s) & (y == 0), near(s, r) & (y == 0)
print(name, "normal flows whose reverse pair attacked within 5 minutes:", f"{int(reverse.sum()):,}", "| whose own pair attacked:", f"{int(same.sum()):,}", "of", f"{int((y == 0).sum()):,}")
rows_ = []
for seed in study.SET["seeds"]:
    with np.load(study.OUT / f"alarms_{name}_{seed}.npz") as z:
        rows = z["rows"]
        for arm in "AD":
            a = np.unpackbits(z[arm], count=len(rows)).astype(bool)
            n = y[rows] == 0
            v, w = reverse[rows], same[rows]
            rows_.append(dict(arm=arm, seed=seed, false_alarms=a[n].mean(), of_them_reverse=v[n & a].mean(), of_them_own_pair=(w & ~v)[n & a].mean(),
                              alarm_rate_reverse=a[n & v].mean() if (n & v).any() else np.nan, without_reverse=a[n & ~v].mean(), without_both=a[n & ~v & ~w].mean()))
print(pd.DataFrame(rows_).round(3).to_string(index=False))
