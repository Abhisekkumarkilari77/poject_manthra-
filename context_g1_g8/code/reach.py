"""Step 2 of PLAN.md: is recall 0.80 at 5% false alarms reachable with the new inputs? usage: reach.py lock | one NETWORK | judge"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
OUT = HERE / "results/step2"
LOCKED = ("PLAN.md", "settings.json", "code/context.py", "code/tables.py", "code/reach.py")
VIEWS = ("old", "plain", "relative", "new_only")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(name):
    from src.xids.features import features
    with np.load(HERE / f"data/{name}.npz") as z:
        t = {k: z[k] for k in z.files}
    source = HERE / "data/iot23_y.npz" if name == "iot23" else ROOT / f"results/g1g8_v2/c2/data/{name}.npz"
    with np.load(source) as z:
        at = slice(None) if name == "iot23" else t["row"]
        y, family = z["y"][at].astype(int), z["family"][at]
        assert name == "iot23" or (z["p"][at] == t["p"]).all()
    old = features(t["p"])
    x = dict(old=old, plain=np.c_[old, t["plain"]], relative=np.c_[old, t["relative"]], new_only=t["plain"])
    return dict(x=x, y=y, family=family, **{k: t[k] for k in ("sender", "receiver", "minute", "group")})


def unit(sender, block):
    return np.asarray(sender, np.int64) * 10_000_000 + block


def split(t, seed, train_flows, scored_flows):
    """(labelled rows, scored rows). They share no sender within 10 minutes (and 5 more on each side), and no copies."""
    rng, m = np.random.default_rng([seed, 201]), t["minute"].astype(np.int64)
    m = m - m.min() + 10
    here = unit(t["sender"], m // 10)
    units, mine, size = np.unique(here, return_inverse=True, return_counts=True)
    order = np.argsort(pd.util.hash_array(units.astype(np.uint64) ^ np.uint64(seed * 7919 + 1)), kind="stable")
    enough = np.searchsorted(np.cumsum(size[order]), train_flows) + 1  # whole blocks in random order until there are enough flows
    lane = np.isin(mine, order[:enough])
    pool = np.flatnonzero(lane)
    a = rng.choice(pool, min(len(pool), train_flows), replace=False)
    labelled = np.unique(here[a])
    near = np.isin(unit(t["sender"], (m + 5) // 10), labelled) | np.isin(unit(t["sender"], (m - 5) // 10), labelled)
    rest = np.flatnonzero(~lane & ~near & ~np.isin(t["group"], t["group"][a]))
    return a, rng.choice(rest, min(len(rest), scored_flows), replace=False)


def best_recall(y, score, limit=0.05):
    """(highest recall with a false alarm rate of at most `limit`, its threshold). Alarm when score >= threshold."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # flows with equal scores stand or fall together
    tp, fp = np.cumsum(t)[last], np.cumsum(1 - t)[last]
    ok = np.flatnonzero(fp <= limit * (y == 0).sum())
    if not len(ok) or not y.sum():
        return 0.0, np.inf
    return float(tp[ok[-1]] / y.sum()), float(s[last[ok[-1]]])


def name_tag(t, a, b):
    """Score of a rule that only remembers which hosts attacked among the labelled flows."""
    y, share = t["y"], []
    for side in ("sender", "receiver"):
        known = pd.Series(y[a]).groupby(t[side][a]).mean()
        share.append(known.reindex(t[side][b]).fillna(y[a].mean()).to_numpy())
    return np.maximum(*share)


def models(seed):
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    return dict(forest=RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", n_jobs=2, random_state=seed),
                lightgbm=LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, min_child_samples=20, class_weight="balanced",
                                        n_jobs=1, deterministic=True, random_state=seed, verbose=-1))


def one(name, chosen):
    t, rows = table(name), []
    for seed in chosen["seeds"]:
        a, b = split(t, seed, chosen["train_flows"], chosen["scored_flows"])
        y, ys, family = t["y"][a], t["y"][b], t["family"][b]
        attackers = np.unique(t["sender"][a][y == 1])
        new = (ys == 1) & ~np.isin(t["sender"][b], attackers)
        base = dict(network=name, seed=seed, train=len(a), train_attacks=int(y.sum()), scored=len(b), scored_attacks=int(ys.sum()),
                    new_attacker_flows=int(new.sum()), name_tag=best_recall(ys, name_tag(t, a, b))[0])
        for view in VIEWS:
            for model, m in models(seed).items():
                score = m.fit(t["x"][view][a], y).predict_proba(t["x"][view][b])[:, 1]
                recall, cut = best_recall(ys, score)
                alarm = score >= cut
                rows.append(base | dict(view=view, model=model, recall=recall, false_alarms=float(alarm[ys == 0].mean()),
                                        recall_new_attackers=float(alarm[new].mean()) if new.any() else None,
                                        by_type={f: [int((family == f).sum()), float(alarm[family == f].mean())] for f in np.unique(family[ys == 1])}))
        print(name, seed, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def verdict(rows, chosen):
    d, out = pd.DataFrame(rows), {}
    for n in chosen["networks"]:
        mean = d[(d.network == n) & d["view"].isin(["plain", "relative"])].groupby(["view", "model"]).recall.mean()
        view, model = mean.idxmax()
        best = d[(d.network == n) & (d["view"] == view) & (d.model == model)]
        out[n] = dict(recall=float(mean.max()), view=view, model=model, old_inputs=float(d[(d.network == n) & (d["view"] == "old")].groupby("model").recall.mean().max()),
                      name_tag=float(best.name_tag.mean()), new_attackers=float(best.recall_new_attackers.astype(float).mean()))
        out[n]["weak"] = bool(out[n]["name_tag"] >= out[n]["recall"] - chosen["name_tag_margin"] or not out[n]["new_attackers"] >= 0.80)
    low = [n for n, v in out.items() if v["recall"] < chosen["needed_on_every_network"]]
    return dict(networks=out, too_low=low, go_on=not low)


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        with (HERE / "results/lock.json").open("x") as f:
            json.dump({k: sha(HERE / k) for k in LOCKED}, f, indent=1)
        sys.exit()
    for k, v in json.loads((HERE / "results/lock.json").read_text()).items():
        assert sha(HERE / k) == v, f"{k} was changed after the lock"
    chosen = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))["step2"]
    if sys.argv[1] == "one":
        one(sys.argv[2], chosen)
    else:
        got = [r for n in chosen["networks"] for r in json.loads((OUT / f"{n}.json").read_text())]
        assert len(got) == len(chosen["networks"]) * len(chosen["seeds"]) * len(VIEWS) * 2
        result = verdict(got, chosen)
        (OUT / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
