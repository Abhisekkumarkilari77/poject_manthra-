"""Written after the lock. Recounts every final run from the saved alarms and the original tables, without study.py. usage: recount.py cic|unsw"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from src.xids import final  # noqa: E402

name = sys.argv[1]
with np.load(ROOT / f"context_g1_g8/data/{name}.npz") as z:
    row, minute, group = z["row"], z["minute"].astype(int), z["group"]
flows = pd.read_parquet(ROOT / f"results/xids/data/{name}.parquet")
start = flows.time.to_numpy().astype("datetime64[s]").astype(np.int64)[row]
assert (flows.time.to_numpy() == flows.time.to_numpy().astype("datetime64[s]")).all()  # whole seconds, so nothing is cut off here
order = np.argsort(start, kind="stable")  # the table is in file order, so equal times keep it
assert (np.diff(row) > 0).all()
labels = final.dev_labels(name)[row][order]
assert set(labels) == {0, 1} and not final.is_holdout(name)[row].any()
start, over, group = start[order], (minute[order] + (2 if name == "cic" else 1)) * 60, group[order]
kinds = [f"{a}|{b}|{c}|{d}|{e}" for a, b, c, d, e in flows[["fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]].iloc[row[order]].astype(np.int64).itertuples(index=False)]
kinds = pd.factorize(np.array(kinds, dtype=object))[0]
f1 = lambda y, a: np.mean([2 * ((a == v) & (y == v)).sum() / max((a == v).sum() + (y == v).sum(), 1) for v in (True, False)])
met = {}
for file in sorted((HERE / "results").glob(f"run_{name}_*.json")):
    r = json.loads(file.read_text(encoding="utf-8"))
    with np.load(HERE / f"results/alarms_{name}_{r['seed']}.npz") as z:
        rows, asked, anywhere, alarms = z["rows"], z["asked"], z["anywhere"], {a: np.unpackbits(z[a], count=len(z["rows"])).astype(bool) for a in "ABCDEF"}
    lane = pd.util.hash_array(group ^ np.uint64(r["seed"] * 7919 + 1)) % 10 == 0
    begin = np.flatnonzero(start > start[99_999])[0] if start[100_000] == start[99_999] else 100_000
    assert (rows == begin + np.flatnonzero(~lane[begin:])).all() and lane[asked].all() and lane[anywhere].all()
    assert len(set(asked)) == len(asked) <= 2000 and len(set(anywhere)) == 2000
    y = labels[rows].astype(bool)
    counts = lambda a, m: [int((a & y & m).sum()), int((a & ~y & m).sum()), int((~a & ~y & m).sum()), int((~a & y & m).sum())]
    everything = np.ones(len(y), bool)
    for arm, a in alarms.items():
        assert counts(a, everything) == list(r["arms"][arm]["counts"]), (file.name, arm)
    # labels in use: every part's labels were asked an hour before it begins, and the flows were over by then
    parts = r["arms"]["A"]["parts"]
    at, first = 0, None
    for p in parts:
        t = int(pd.Timestamp(p["begins"]).timestamp())
        have = asked[:p["labels"]]
        assert (over[have] <= t - 3600).all() and labels[have].sum() == p["label_attacks"]
        n = sum(p["counts"])
        assert start[rows[at:at + n]].min() >= t
        at += n
    assert at == len(rows)
    clean = ~np.isin(kinds[rows], kinds[asked[:parts[-1]["labels"]]])
    assert counts(alarms["A"], clean) == list(r["arms"]["A"]["without_copies"]) and counts(alarms["F"], clean) == list(r["F_without_copies_of_A"])
    ok = lambda a, m: bool(a[y & m].mean() >= 0.8 and a[~y & m].mean() <= 0.05 and f1(y[m], a[m]) > f1(y[m], alarms["F"][m]))
    met[r["seed"]] = {arm: ok(alarms[arm], everything) for arm in "ABCDE"} | {"A without copies": ok(alarms["A"], clean)}
print(name, "all counts, labels and times agree in", len(met), "runs")
print(pd.DataFrame(met).T.sum().to_dict())
