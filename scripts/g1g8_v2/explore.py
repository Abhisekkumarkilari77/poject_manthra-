"""Exploratory G1/G8 runs on the rebuilt UNSW and CIC Friday flows. Rules: configs/g1g8_v2/explore.json."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/g1g8_v2")]
import cic_friday  # noqa: E402
import match  # noqa: E402
from xids2.features import tables  # noqa: E402
from xids2.label_match import match_events  # noqa: E402

RAW = ROOT / "Data_sets/raw_v2"


def read(path):
    d = pd.read_parquet(path)
    d["start"] = d.bidirectional_first_seen_ms / 1000
    d["end"] = d.bidirectional_last_seen_ms / 1000
    return d[d.protocol.isin([6, 17])]


def labelled(name, cfg):
    """(old features, new features, label) with conflicting and unmatched flows removed and repeats capped."""
    if name == "unsw":
        pilot = json.loads((ROOT / "configs/g1g8_v2/pilot.json").read_text())
        d = pd.concat([read(RAW / f"flows/{n}.parquet") for n in pilot["captures"]], ignore_index=True)
        _, kinds = match_events(d, match.read_events(pilot), 1)
        y = (kinds > 0).astype(int)
    else:
        rules = json.loads((ROOT / "configs/g1g8_v2/cic_friday.json").read_text())
        d = read(RAW / "flows/cic_friday.parquet").reset_index(drop=True)
        events = cic_friday.read_events(rules)
        attack, benign = events[events.category != "BENIGN"], events[events.category == "BENIGN"]
        a = match_events(d, attack, 1)[1] > 0
        b = match_events(d, benign, 1)[1] > 0
        y = np.where(a & ~b, 1, np.where(b & ~a, 0, -1))
    old, new = tables(d, cfg["header_bytes_removed_per_packet"][name], cfg["host_window_seconds"])
    same = d[["protocol", "bidirectional_duration_ms", "src2dst_packets", "dst2src_packets", "src2dst_bytes",
              "dst2src_bytes"]].assign(y=y).reset_index(drop=True)
    keep = (same.groupby(list(same.columns)).cumcount().to_numpy() < cfg["identical_flow_cap"]) & (y >= 0)
    return old[keep].reset_index(drop=True), new[keep].reset_index(drop=True), y[keep]


def fit(x, y, weight, cfg, seed):
    p = {k: v for k, v in cfg["model"].items() if k != "name"}
    return lgb.LGBMClassifier(**p, random_state=seed, verbose=-1).fit(x, y, sample_weight=weight)


def threshold(normal_scores):
    """Alarm when the score is above this: 5% of these normal flows would alarm."""
    return np.quantile(normal_scores, 0.95, method="higher")


def measure(y, alarm):
    return {"recall": float(alarm[y == 1].mean()), "false_alarm": float(alarm[y == 0].mean()),
            "macro_f1": float(f1_score(y, alarm, average="macro"))}


def pick_labels(model, x, cfg, rng):
    """250 random target flows, then the 250 the source model is least sure about."""
    n = cfg["target_labels"]
    first = rng.choice(len(x), n["random"], replace=False)
    unsure = np.abs(model.predict_proba(x)[:, 1] - 0.5)
    unsure[first] = np.inf
    return first, np.argsort(unsure, kind="stable")[:n["least_sure"]]


def adapt(xs, ys, xt, yt, first, rest, cfg, seed):
    """Train on source plus the labelled target flows; set the threshold from out-of-fold scores of the random ones."""
    labelled_rows = np.concatenate([first, rest])
    w = cfg["target_labels"]["weight"]

    def train(rows):
        x = pd.concat([xs, xt.iloc[rows]], ignore_index=True)
        y = np.concatenate([ys, yt[rows]])
        return fit(x, y, np.concatenate([np.ones(len(ys)), np.full(len(rows), w)]), cfg, seed)

    scores = np.full(len(first), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(first, yt[first]):
        m = train(np.concatenate([first[tr], rest]))
        scores[te] = m.predict_proba(xt.iloc[first[te]])[:, 1]
    return train(labelled_rows), threshold(scores[yt[first] == 0])


def anomaly(x, seed):
    forest = IsolationForest(n_estimators=100, max_samples=4096, random_state=seed).fit(x)
    return x.assign(anomaly_score=-forest.score_samples(x))


def auc_side(x, y):
    return np.array([np.sign(roc_auc_score(y, x[c]) - 0.5) for c in x.columns])


def main():
    cfg = json.loads((ROOT / "configs/g1g8_v2/explore.json").read_text())
    data = {name: labelled(name, cfg) for name in ("unsw", "cic")}
    for name, (_, _, y) in data.items():
        print(name, "flows", len(y), "attacks", int(y.sum()), flush=True)
    rows = []
    for source, target in cfg["directions"]:
        for seed in cfg["seeds"]:
            rng = np.random.default_rng(seed)
            ys_all, yt = data[source][2], data[target][2]
            order = rng.permutation(len(ys_all))
            train = order[:cfg["source_rows"]["train"]]
            valid = order[len(train):len(train) + cfg["source_rows"]["validation"]]
            ys = ys_all[train]
            old_s, new_s = data[source][0], data[source][1]
            old_t, new_t = data[target][0], data[target][1]
            sets = {"old": (old_s, old_t), "new": (new_s, new_t)}
            base = {k: fit(s.iloc[train], ys, None, cfg, seed) for k, (s, _) in sets.items()}
            first, rest = pick_labels(base["new"], new_t, cfg, np.random.default_rng(seed + 1))
            used = np.concatenate([first, rest])
            test = np.setdiff1d(np.arange(len(yt)), used)

            def record(run, model, cut, x, features):
                score = model.predict_proba(x.iloc[test])[:, 1]
                rows.append({"source": source, "target": target, "seed": seed, "run": run, "features": features,
                             **measure(yt[test], (score > cut).astype(int)), "auc": float(roc_auc_score(yt[test], score))})

            for k, (s, t) in sets.items():
                cut = threshold(base[k].predict_proba(s.iloc[valid[ys_all[valid] == 0]])[:, 1])
                record(f"{k}_0", base[k], cut, t, s.shape[1])
                model, cut = adapt(s.iloc[train], ys, t, yt, first, rest, cfg, seed)
                record(f"{k}_500", model, cut, t, s.shape[1])
                # the same features inside one network, as a reference: can they detect at all?
                inside = fit(s.iloc[train], ys, None, cfg, seed)
                own = valid[len(valid) // 2:]
                cut = threshold(inside.predict_proba(s.iloc[valid[: len(valid) // 2]][ys_all[valid[: len(valid) // 2]] == 0])[:, 1])
                score = inside.predict_proba(s.iloc[own])[:, 1]
                rows.append({"source": source, "target": source, "seed": seed, "run": f"{k}_within", "features": s.shape[1],
                             **measure(ys_all[own], (score > cut).astype(int)), "auc": float(roc_auc_score(ys_all[own], score))})

            side_s = auc_side(new_s.iloc[train], ys)
            side_t = auc_side(new_t.iloc[used], yt[used])
            stable = list(new_s.columns[(side_s == side_t) & (side_s != 0)])
            model, cut = adapt(new_s[stable].iloc[train], ys, new_t[stable], yt, first, rest, cfg, seed)
            record("stable_500", model, cut, new_t[stable], len(stable))

            a_s, a_t = anomaly(new_s, seed), anomaly(new_t, seed)
            model, cut = adapt(a_s.iloc[train], ys, a_t, yt, first, rest, cfg, seed)
            record("anomaly_500", model, cut, a_t, a_s.shape[1])
            print(source, "->", target, "seed", seed, "done", flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results/g1g8_v2/explore_runs.csv", index=False)
    print(r.groupby(["source", "target", "run"])[["recall", "false_alarm", "macro_f1", "auc"]].agg(["mean", "min", "max"]).round(3).to_string())
    g1 = {run: int(((g.recall >= 0.8) & (g.false_alarm <= 0.05)).sum())
          for run, g in r[r.run.str.endswith(("_0", "_500"))].groupby("run")}
    gain = (r[r.run == "stable_500"].set_index(["source", "seed"]).macro_f1
            - r[r.run == "new_500"].set_index(["source", "seed"]).macro_f1)
    print("runs of 12 meeting the G1 mark:", g1)
    print("G8 gain stable over all new: mean", round(float(gain.mean()), 4), "runs above 0.01:", int((gain > 0.01).sum()), "of", len(gain))


if __name__ == "__main__":
    main()
