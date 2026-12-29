"""PLAN.md in one run. usage: run.py trial NETWORK | lock | choose NETWORK | one NETWORK | judge

trial  : made-up labels, no label file is opened, nothing is saved. For finding mistakes before the lock.
choose : splits and choices of all seeds, saved before any label is opened.
one    : opens the labels, trains and scores. judge: applies the pass mark.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE / "code"), str(ROOT / "context_g1_g8/code"), str(ROOT)]
import choose  # noqa: E402
import reach_one_class  # noqa: E402  (a run whose labels hold one class only scores 0 instead of crashing)
from src.xids.features import features  # noqa: E402

reach = reach_one_class.reach
OUT = HERE / "results"
SET = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
VIEWS, WAYS = ("old", "plain", "relative"), ("random", "spread")
TABLES = {n: ROOT / f"context_g1_g8/data/{n}.npz" for n in SET["networks"]}
LABELS = {n: ROOT / f"results/g1g8_v2/c2/data/{n}.npz" for n in SET["networks"]} | {"iot23": ROOT / "context_g1_g8/data/iot23_y.npz"}
LOCKED = [HERE / k for k in ("PLAN.md", "settings.json", "code/choose.py", "code/run.py", "checks/check_choice.py")] + [
    ROOT / k for k in ("context_g1_g8/code/reach.py", "context_g1_g8/code/reach_one_class.py", "src/xids/features.py")] + [
    *TABLES.values(), *LABELS.values()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def locked():
    for k, v in json.loads((OUT / "lock.json").read_text(encoding="utf-8")).items():
        assert sha(ROOT / k) == v, f"{k} was changed after the lock"


def table(name):
    """Everything except labels."""
    with np.load(TABLES[name]) as z:
        t = {k: z[k] for k in z.files}
    old = features(t["p"])
    return t | dict(x=dict(old=old, plain=np.c_[old, t["plain"]], relative=np.c_[old, t["relative"]]))


def labels(name, t):
    with np.load(LABELS[name]) as z:
        at = slice(None) if name == "iot23" else t["row"]
        assert name == "iot23" or (z["p"][at] == t["p"]).all()
        y, family = z["y"][at].astype(int), z["family"][at]
    assert len(y) == len(t["minute"])
    return y, family


def choices(t, seed):
    pool, scored = choose.halves(t["sender"], t["minute"], t["group"], seed)
    return dict(pool=pool, scored=scored, random=choose.random_choice(pool, SET["labels"], seed),
                spread=choose.spread_choice(pool, t["x"]["plain"], t["sender"], t["minute"], SET["labels"], SET["groups"], seed))


def score(name, t, y, family, seed, c):
    t, b, rows = t | dict(y=y), c["scored"], []
    ys, types = y[b], family[b]
    for way in WAYS:
        a = c[way]
        new = (ys == 1) & ~np.isin(t["sender"][b], np.unique(t["sender"][a][y[a] == 1]))
        base = dict(network=name, seed=seed, way=way, labels=len(a), label_attacks=int(y[a].sum()), hosts_in_labels=len(np.unique(t["sender"][a])),
                    label_types={str(f): int(n) for f, n in zip(*np.unique(family[a][y[a] == 1], return_counts=True))},
                    scored=len(b), scored_attacks=int(ys.sum()), new_attacker_flows=int(new.sum()),
                    name_tag=reach.best_recall(ys, reach.name_tag(t, a, b), SET["false_alarms"])[0])
        for view in VIEWS:
            for model, m in reach.models(seed).items():
                s = m.fit(t["x"][view][a], y[a]).predict_proba(t["x"][view][b])[:, 1]
                recall, cut = reach.best_recall(ys, s, SET["false_alarms"])
                alarm = s >= cut
                rows.append(base | dict(view=view, model=model, recall=recall, false_alarms=float(alarm[ys == 0].mean()) if (ys == 0).any() else None,
                                        recall_new_attackers=float(alarm[new].mean()) if new.any() else None,
                                        by_type={str(f): [int((types == f).sum()), float(alarm[types == f].mean())] for f in np.unique(types[ys == 1])}))
    return rows


def verdict(rows, chosen):
    d, out = pd.DataFrame(rows), {}
    deciding = d[d["view"].isin(chosen["deciding_views"])]
    for n in chosen["networks"]:
        own = {w: deciding[(deciding.network == n) & (deciding.way == w)].groupby(["view", "model"]).recall.mean() for w in WAYS}
        view, model = own["spread"].idxmax()
        best = d[(d.network == n) & (d["view"] == view) & (d.model == model)]
        spread, random = (best[best.way == w].sort_values("seed") for w in ("spread", "random"))
        gain = spread.recall.to_numpy() - random.recall.to_numpy()
        recall, new = float(own["spread"].max()), float(spread.recall_new_attackers.astype(float).mean())
        out[n] = dict(recall=recall, view=view, model=model, random_same_detector=float(random.recall.mean()), random_best=float(own["random"].max()),
                      gain=float(gain.mean()), seeds_better=int((gain > 0).sum()), by_seed=dict(zip(map(str, spread.seed), map(float, spread.recall))),
                      old_inputs=float(d[(d.network == n) & (d["view"] == "old") & (d.way == "spread")].groupby("model").recall.mean().max()),
                      name_tag=float(spread.name_tag.mean()), new_attackers=new,
                      weak=bool(spread.name_tag.mean() >= recall - chosen["name_tag_margin"] or not new >= chosen["new_attackers_needed"]))
    low = [n for n, v in out.items() if v["recall"] < chosen["needed_on_every_network"]]
    each = deciding[deciding.way == "spread"].groupby(["view", "model", "network"]).recall.mean().unstack()
    one = bool((each >= chosen["needed_on_every_network"]).all(axis=1).any())
    return dict(networks=out, too_low=low, passed=not low, one_detector_passes_everywhere=one,
                weak=None if low else bool(not one or any(v["weak"] for v in out.values())))


def main(step, name=None):
    began = time.time()
    if step == "trial":
        t, fake = table(name), np.random.default_rng(0)
        y = (fake.random(len(t["minute"])) < 0.3).astype(int)
        rows = [r for seed in SET["seeds"][:1] for r in score(name, t, y, np.where(y == 1, "made_up", "-"), seed, choices(t, seed))]
        return print(name, "trial", round(time.time() - began), "s", [round(r["recall"], 3) for r in rows])
    if step == "lock":
        with (OUT / "lock.json").open("x", encoding="utf-8") as f:
            json.dump({k.relative_to(ROOT).as_posix(): sha(k) for k in LOCKED}, f, indent=1)
        return None
    locked()
    if step == "choose":
        t = table(name)
        with (OUT / f"choice_{name}.npz").open("xb") as f:
            np.savez(f, **{f"{k}_{seed}": v for seed in SET["seeds"] for k, v in choices(t, seed).items()})
        (OUT / f"choice_{name}.sha256").write_text(sha(OUT / f"choice_{name}.npz"), encoding="utf-8")
        return print(name, "chosen", round(time.time() - began), "s")
    if step == "one":
        assert not (OUT / f"runs_{name}.json").exists(), "already run"
        assert sha(OUT / f"choice_{name}.npz") == (OUT / f"choice_{name}.sha256").read_text(encoding="utf-8")
        with np.load(OUT / f"choice_{name}.npz") as z:
            made = {seed: {k: z[f"{k}_{seed}"] for k in ("scored", *WAYS)} for seed in SET["seeds"]}
        t = table(name)
        y, family = labels(name, t)
        rows = [r for seed in SET["seeds"] for r in score(name, t, y, family, seed, made[seed])]
        (OUT / f"runs_{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        return print(name, "done", round(time.time() - began), "s")
    rows = [r for n in SET["networks"] for r in json.loads((OUT / f"runs_{n}.json").read_text(encoding="utf-8"))]
    assert len(rows) == len(SET["networks"]) * len(SET["seeds"]) * len(WAYS) * len(VIEWS) * 2
    result = verdict(rows, SET)
    (OUT / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
