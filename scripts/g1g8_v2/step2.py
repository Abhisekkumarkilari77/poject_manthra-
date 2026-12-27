"""Exploratory step 2 for G1. Rules: configs/g1g8_v2/step2.json. Data and baseline come from explore.py."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

import explore as ex

CFG = json.loads((ex.ROOT / "configs/g1g8_v2/explore.json").read_text())
STEP = json.loads((ex.ROOT / "configs/g1g8_v2/step2.json").read_text())
OUT = ex.ROOT / "results/g1g8_v2/step2_runs.csv"


def load(name):
    """explore.labelled plus, for the same rows, whether a flow is in the later half of its capture."""
    seen = []
    real = ex.tables

    def keep_frame(d, *a):
        seen.append(d)
        return real(d, *a)

    ex.tables = keep_frame
    old, new, y = ex.labelled(name, CFG)
    ex.tables = real
    d = seen[0].reset_index(drop=True)
    if name == "unsw":
        caps = json.loads((ex.ROOT / "configs/g1g8_v2/pilot.json").read_text())["captures"]
        capture = np.concatenate([np.full(len(ex.read(ex.RAW / f"flows/{n}.parquet")), i) for i, n in enumerate(caps)])
        label = (ex.match_events(d, ex.match.read_events(json.loads((ex.ROOT / "configs/g1g8_v2/pilot.json").read_text())), 1)[1] > 0).astype(int)
    else:
        rules = json.loads((ex.ROOT / "configs/g1g8_v2/cic_friday.json").read_text())
        capture = np.zeros(len(d), int)
        events = ex.cic_friday.read_events(rules)
        a = ex.match_events(d, events[events.category != "BENIGN"], 1)[1] > 0
        b = ex.match_events(d, events[events.category == "BENIGN"], 1)[1] > 0
        label = np.where(a & ~b, 1, np.where(b & ~a, 0, -1))
    start = pd.Series(d.start.to_numpy())
    later = (start > start.groupby(capture).transform("median")).to_numpy()
    same = d[["protocol", "bidirectional_duration_ms", "src2dst_packets", "dst2src_packets", "src2dst_bytes",
              "dst2src_bytes"]].assign(y=label).reset_index(drop=True)
    keep = (same.groupby(list(same.columns)).cumcount().to_numpy() < CFG["identical_flow_cap"]) & (label >= 0)
    assert np.array_equal(label[keep], y)
    return new, y, later[keep]


def cautious(normal):
    s = np.sort(normal)[::-1]
    n, best = len(s), s[0]
    for k in range(n):
        if beta.ppf(0.8, k + 1, n - k) > 0.05:
            break
        best = s[k]
    return best


def train(xs, ys, xt, yt, rows, seed, ensemble):
    x = pd.concat([xs, xt.iloc[rows]], ignore_index=True)
    y = np.concatenate([ys, yt[rows]])
    w = np.concatenate([np.ones(len(ys)), np.full(len(rows), CFG["target_labels"]["weight"])])
    models = [ex.fit(x, y, w, CFG, seed)]
    if ensemble:
        models.append(RandomForestClassifier(200, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(x, y, sample_weight=w))
    return lambda v: np.mean([m.predict_proba(v)[:, 1] for m in models], axis=0)


def run(xs, ys, xt, yt, pool, test, base, seed, ensemble=False, rounds=False, cut="q95"):
    """pool: rows that may be labelled; test: rows scored (labelled rows are removed)."""
    rng = np.random.default_rng(seed + 1)
    first = rng.choice(pool, 250, replace=False)
    rest = np.empty(0, int)
    model = base
    for size in ((125, 125) if rounds else (250,)):
        unsure = np.abs(model.predict_proba(xt.iloc[pool])[:, 1] - 0.5) if model is base else np.abs(model(xt.iloc[pool]) - 0.5)
        unsure[np.isin(pool, np.r_[first, rest])] = np.inf
        rest = np.r_[rest, pool[np.argsort(unsure, kind="stable")[:size]]]
        if rounds and len(rest) < 250:
            model = train(xs, ys, xt, yt, np.r_[first, rest], seed, ensemble)
    scores = np.full(len(first), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(first, yt[first]):
        scores[te] = train(xs, ys, xt, yt, np.r_[first[tr], rest], seed, ensemble)(xt.iloc[first[te]])
    normal = scores[yt[first] == 0]
    threshold = cautious(normal) if cut == "cautious" else np.quantile(normal, {"q95": 0.95, "q96": 0.96}[cut], method="higher")
    final = train(xs, ys, xt, yt, np.r_[first, rest], seed, ensemble)
    left = np.setdiff1d(test, np.r_[first, rest])
    return ex.measure(yt[left], (final(xt.iloc[left]) > threshold).astype(int))


def iso(x, fit_rows, seed):
    f = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed).fit(x.iloc[fit_rows])
    return x.assign(anomaly_score=-f.score_samples(x))


def met(g):
    return int(((g.recall >= 0.8) & (g.false_alarm <= 0.05)).sum())


def main():
    data = {n: load(n) for n in ("unsw", "cic")}
    rows = []

    def every(names, time=False):
        for source, target in CFG["directions"]:
            for seed in STEP["seeds"]:
                order = np.random.default_rng(seed).permutation(len(data[source][1]))[:CFG["source_rows"]["train"]]
                ys = data[source][1][order]
                new_t, yt, later = data[target]
                all_rows = np.arange(len(yt))
                pool, test = (all_rows[~later], all_rows[later]) if time else (all_rows, all_rows)
                xs = iso(data[source][0], np.arange(len(data[source][0])), seed).iloc[order]
                xt = iso(new_t, pool, seed)
                base = ex.fit(xs, ys, None, CFG, seed)  # picks the least-sure labels, as in explore.py
                base_new = ex.fit(data[source][0].iloc[order], ys, None, CFG, seed)

                class Plain:  # explore.py picks them without the isolation score
                    predict_proba = staticmethod(lambda v: base_new.predict_proba(v.drop(columns="anomaly_score")))

                for name, kw in names.items():
                    m = run(xs, ys, xt, yt, pool, test, Plain, seed, **kw)
                    rows.append({"source": source, "target": target, "seed": seed, "run": name, **m})
                    pd.DataFrame(rows).to_csv(OUT, index=False)
                print(source, target, seed, "time" if time else "", "done", flush=True)

    ways = {"baseline": {}, "w1_margin": {"cut": "q96"}, "w2_cautious": {"cut": "cautious"},
            "w3_ensemble": {"ensemble": True}, "w4_two_rounds": {"rounds": True}}
    every(ways)
    r = pd.DataFrame(rows)
    count = {n: met(r[r.run == n]) for n in ways}
    good = [n for n in ways if n != "baseline" and count[n] > count["baseline"]]
    cuts = sorted((n for n in good if "cut" in ways[n]), key=lambda n: (-count[n], r[r.run == n].false_alarm.mean()))
    combined = {}
    for n in [n for n in good if "cut" not in ways[n]] + cuts[:1]:
        combined |= ways[n]
    print("runs meeting the mark:", count, "combined:", combined or "none", flush=True)
    if len(good) > 1:
        every({"combined": combined})
    timed = {"time_baseline": {}}
    if good:
        timed["time_combined"] = combined
    every(timed, time=True)
    r = pd.DataFrame(rows)
    print(r.groupby(["run", "source"])[["recall", "false_alarm"]].mean().round(3).to_string())
    print({n: met(g) for n, g in r.groupby("run")})


if __name__ == "__main__":
    main()
