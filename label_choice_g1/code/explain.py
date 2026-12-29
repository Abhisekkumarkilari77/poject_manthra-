"""Written AFTER the result was known, to explain it. It changes no result and decides nothing. usage: explain.py NETWORK

1. Refits the winning detector and checks that it repeats the locked recall.
2. Splits its recall by how close a scored attack is to a labelled one: same receiver within 10 minutes, same recording within
   10 minutes, or neither.
3. Counts how many traffic blocks the labels of context_g1_g8 came from, compared with this study.
"""
import json
import sys

import numpy as np

import run
from run import OUT, ROOT, SET, WAYS, reach


def near(place, minute, a, b, reach_minutes=10):
    """True for rows b with a row of a at the same place within some minutes."""
    base = 10_000_000
    m = minute.astype(np.int64) - int(minute.min()) + reach_minutes
    here = np.unique(place[a].astype(np.int64) * base + m[a])
    ask = place[b].astype(np.int64) * base + m[b]
    i = np.searchsorted(here, ask - reach_minutes)
    return (i < len(here)) & (here[np.minimum(i, len(here) - 1)] <= ask + reach_minutes)


def main(name):
    run.locked()
    best = json.loads((OUT / "verdict.json").read_text(encoding="utf-8"))["networks"][name]
    old = {(r["seed"], r["way"]): r["recall"] for r in json.loads((OUT / f"runs_{name}.json").read_text(encoding="utf-8"))
           if (r["view"], r["model"]) == (best["view"], best["model"])}
    t = run.table(name)
    y, _ = run.labels(name, t)
    recording = {"iot23": t["sender"] // 100_000_000, "nidd": t["minute"] // 1440, "toniot": np.zeros(len(y), np.int64)}[name]
    _, block = run.choose.blocks(t["sender"], t["minute"])
    here = block(t["minute"].astype(np.int64) - int(t["minute"].min()) + 10)
    before = json.loads((ROOT / "context_g1_g8/settings.json").read_text(encoding="utf-8"))["step2"]
    out = []
    with np.load(OUT / f"choice_{name}.npz") as z:
        for seed in SET["seeds"]:
            b = z[f"scored_{seed}"]
            attack, x = y[b] == 1, t["x"][best["view"]]
            first, _ = reach.split(t, seed, before["train_flows"], before["scored_flows"])
            row = dict(network=name, seed=seed, scored_normal=int((~attack).sum()), blocks_context_study=len(np.unique(here[first])),
                       attack_blocks_context_study=len(np.unique(here[first][y[first] == 1])))
            for way in WAYS:
                a = z[f"{way}_{seed}"]
                s = reach.models(seed)[best["model"]].fit(x[a], y[a]).predict_proba(x[b])[:, 1]
                recall, cut = reach.best_recall(y[b], s, SET["false_alarms"])
                assert abs(recall - old[seed, way]) < 1e-12, "the locked result was not repeated"
                known, alarm = a[y[a] == 1], s >= cut
                event = near(t["receiver"], t["minute"], known, b)
                close = near(recording, t["minute"], known, b) & ~event
                parts = dict(same_receiver_10_min=event, same_recording_10_min=close, neither=~event & ~close)
                row[way] = dict(recall=recall, blocks=len(np.unique(here[a])), attack_blocks=len(np.unique(here[known])),
                                **{k: [int((p & attack).sum()), float(alarm[p & attack].mean()) if (p & attack).any() else None] for k, p in parts.items()})
            out.append(row)
    (OUT / f"explain_{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        print(json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1])
