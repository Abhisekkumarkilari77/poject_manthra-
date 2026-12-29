"""usage: campaign3.py choose | freeze | gates | judge   (docs/G1_G8_PLAN_C3.md, steps 3 to 7)"""
from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core3 as core  # noqa: E402
from core3 import c1, engine  # noqa: E402

HERE, ROOT, OUT = core.HERE, core.ROOT, core.OUT
SEEDS, NOVEL = (11, 22, 42), {"R1": False, "R2": True}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_plan():
    assert (HERE / "plan.sha256").read_text().split()[0] == sha(ROOT / "docs/G1_G8_PLAN_C3.md"), "the approved plan was changed"
    assert json.loads((OUT / "agreement.json").read_text())["go_on"] and json.loads((OUT / "unsw_link.json").read_text())["ok"]


# Step 3: HIKARI-2021 as the new network ---------------------------------------------------------------------------
def turn(seed):
    path = OUT / "choose" / f"hikari_{seed}.json"
    if path.exists():
        return
    t, rng = core.table("hikari"), np.random.default_rng([seed, 85])
    lane = pd.util.hash_array(np.asarray(t["group"]) ^ np.uint64(seed * 7919 + 1)) % 10 < 1
    pool, rest = np.flatnonzero(lane), np.flatnonzero(~lane)
    lab, test = rng.choice(pool, 500, replace=False), np.sort(rng.choice(rest, 100000, replace=False))
    y, yt = np.asarray(t["y"][lab]).astype(int), np.asarray(t["y"][test]).astype(int)
    everything, chosen = list(range(core.width())), core.consistent(core.directions("hikari", seed))
    rows = []
    for method in core.METHODS:
        for name, columns in (("all", everything), ("chosen", chosen), ("old13", core.OLD)):
            source, valid = core.sources("hikari", seed, columns, NOVEL[method])
            own = core.strange(core.draw(t["x"][pool], rng_own(seed)), columns, seed) if NOVEL[method] else None
            xl, xt = core.view(t["x"][lab], columns, own), core.view(t["x"][test], columns, own)
            zero, state = core.fit_zero(source, valid, seed), core.fit_labelled(xl, y, source, seed)
            alone = core.fit_labelled(xl, y, (source[0][:0], source[1][:0]), seed)
            for arm, got in dict(zero=zero, labelled=state or zero, labels_only=alone).items():
                if got is None:
                    continue
                c = engine.confusion(yt, core.alarm_score(got[0], xt) >= got[1])
                rows.append(dict(target="hikari", seed=seed, method=method, features=name, arm=arm, columns=columns, counts=c,
                                 fallback=arm == "labelled" and state is None, labelled_attacks=int(y.sum()), **core.rates(c)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    print("turn", seed, flush=True)


def rng_own(seed):
    return np.random.default_rng([seed, 86])


def pick_method(d):
    """Higher mean macro-F1 (all inputs, labelled); a tie goes to the simpler R1."""
    mean = d.groupby("method").macro_f1.mean().reindex(core.METHODS)
    return str(mean.idxmax()), mean.to_dict()


def early_stop(d, method):
    m = d[(d.method == method) & (d.arm == "labelled")].groupby("features")[["recall", "fpr", "macro_f1"]].mean()
    gain = float(m.macro_f1["chosen"] - m.macro_f1["all"])
    return dict(recall=float(m.recall["all"]), fpr=float(m.fpr["all"]), g8_gain=gain,
                g1_ok=bool(m.recall["all"] >= 0.80 and m.fpr["all"] <= 0.05), g8_ok=gain > 0.01)


def choose():
    Parallel(n_jobs=3)(delayed(turn)(s) for s in SEEDS)
    d = pd.DataFrame([r for f in sorted((OUT / "choose").glob("*.json")) for r in json.loads(f.read_text())])
    assert set(d.seed) == set(SEEDS)
    d.drop(columns="counts").to_csv(OUT / "choose.csv", index=False)
    method, means = pick_method(d[(d.features == "all") & (d.arm == "labelled")])
    stop = early_stop(d, method)
    result = dict(method=method, mean_macro_f1=means, **stop, go_on=stop["g1_ok"] and stop["g8_ok"])
    (OUT / "choice.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(d.groupby(["method", "features", "arm"])[["recall", "fpr", "macro_f1"]].mean().round(3).to_string())
    print(d[["seed", "method", "features", "labelled_attacks", "fallback", "columns"]].drop_duplicates(["seed", "features"]).to_string())


# Steps 5 to 7: one pass over CIC and UNSW -------------------------------------------------------------------------
def frozen_files():
    return ["docs/G1_G8_PLAN_C3.md", *(f"research/{p}" for p in ("g1_g8_c3/data.py", "g1_g8_c3/core3.py", "g1_g8_c3/campaign3.py", "g1_g8_c3/settings.json",
            "g1_g8_c2/core.py", "g1_g8_v2/engine.py", "g1_g8_v2/run.py")), "results/g1g8_v2/c3/choice.json", "results/g1g8_v2/c3/agreement.json",
            *(f.relative_to(ROOT).as_posix() for f in sorted((OUT / "data").glob("*.npy")))]


def allowed():
    assert json.loads((OUT / "choice.json").read_text())["go_on"], "early stop: the gates may not be run"


def freeze():
    allowed()
    with (OUT / "freeze.json").open("x", encoding="utf-8") as f:
        json.dump({p: sha(ROOT / p) for p in frozen_files()}, f, indent=1)


def check_frozen():
    allowed()
    assert all(sha(ROOT / p) == h for p, h in json.loads((OUT / "freeze.json").read_text()).items()), "changed after the freeze"


def spans_for(target, start):
    if target == "cic":
        return engine.blocks(start, 100000, 100000)
    warmup = len(start) // 5
    return engine.blocks(start, warmup, -(-(len(start) - warmup) // 20))


def replay(target, t, seed, columns, novelty, with_sources=True, labels=True):
    """Time-ordered run: 10 batches of 50 labels from the annotation lane, each one hour late (arm A3 of campaign c1)."""
    x, y, start, available = t["x"], np.asarray(t["y"]).astype(int), np.asarray(t["start"]), np.asarray(t["available"])
    lane = pd.util.hash_array(np.asarray(t["group"]) ^ np.uint64(seed * 7919 + 1)) % 10 < 1
    spans, rng = spans_for(target, start), np.random.default_rng([seed, 41])
    source, valid = core.sources(target, seed, columns, novelty)
    zero = core.fit_zero(source, valid, seed) if with_sources else None
    if not with_sources:
        source = source[0][:0], source[1][:0]
    broker = engine.Broker(y, lane, available, 500, 3600)
    state, used, own, ids, alarms, counts = zero, 0, None, [], [], []
    for number, (a, b) in enumerate(spans, 1):
        now = start[a]
        have, truth = broker.released(now)
        if novelty:  # finished flows only
            done = np.flatnonzero(available[:a] <= now)
            own = core.strange(np.asarray(x[np.sort(np.random.default_rng([seed, 87, number]).choice(done, min(5000, len(done)), replace=False))]), columns, seed)
        if labels and len(have) and (novelty or len(have) != used):
            state, used = core.fit_labelled(core.view(x[have], columns, own), truth, source, seed) or state, len(have)
        where = np.flatnonzero(~lane[a:b]) + a
        alarm = core.alarm_score(state[0], core.view(x[where], columns, own)) >= state[1] if state else np.zeros(len(where), bool)
        ids.append(where), alarms.append(alarm), counts.append(engine.confusion(y[where], alarm))
        if labels and number <= 10:
            low = 0 if number == 1 else spans[number - 2][0]
            pool = low + np.flatnonzero(lane[low:a] & (available[low:a] <= now))
            pool = pool[~np.isin(pool, broker.queried)]
            broker.request(rng.choice(pool, min(50, len(pool)), replace=False), now)
    return dict(ids=np.concatenate(ids), alarm=np.concatenate(alarms), counts=counts, queried=broker.queried)


def gate_run(run_id):
    pair, seed = run_id.split(":")
    target, seed = pair.split(">")[1], int(seed)
    novelty, n = NOVEL[json.loads((OUT / "choice.json").read_text())["method"]], core.width()
    t, chosen, rng = core.table(target), core.consistent(core.directions(target, seed)), np.random.default_rng([seed, 88])
    arms = dict(final=(list(range(n)), {}), zero=(list(range(n)), dict(labels=False)), chosen=(chosen, {}), old13=(core.OLD, {}),
                labels_only=(list(range(n)), dict(with_sources=False)))
    arms |= {f"random{i}": (sorted(rng.choice(n, len(chosen), replace=False).tolist()), {}) for i in range(5)}
    for arm, (columns, kw) in arms.items():
        path = OUT / "gates" / f"{target}_{seed}_{arm}.json"
        if path.exists():
            continue
        r = replay(target, t, seed, columns, novelty, **kw)
        y, key = np.asarray(t["y"][r["ids"]]).astype(int), np.asarray(t["key"])
        clean = ~np.isin(key[r["ids"]], key[r["queried"]])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), rows=t["row"][r["ids"]], alarm=r["alarm"], queried=t["row"][r["queried"]])
        path.write_text(json.dumps(dict(target=target, seed=seed, arm=arm, columns=columns, counts=engine.confusion(y, r["alarm"]),
                                        no_copies=engine.confusion(y[clean], r["alarm"][clean]), blocks=r["counts"], labelled=len(r["queried"]),
                                        labelled_attacks=int(np.asarray(t["y"])[r["queried"]].sum()))), encoding="utf-8")
        print(run_id, arm, flush=True)


def judge():
    d = {(r["target"], r["seed"], r["arm"]): r for r in (json.loads(f.read_text()) for f in (OUT / "gates").glob("*.json"))}
    g1, g8, rows = {}, {}, []
    for i in c1.IDS:
        target, seed = i.split(">")[1].split(":")[0], int(i.split(":")[1])
        f1 = lambda arm: engine.macro_f1(*d[target, seed, arm]["counts"])
        g1[i] = bool(engine.g1_passes(*d[target, seed, "final"]["counts"])) and f1("final") > f1("zero")
        gain = f1("chosen") - f1("final")
        low, high = engine.gain_interval(d[target, seed, "chosen"]["blocks"], d[target, seed, "final"]["blocks"], 2000, 7)
        g8[i] = gain > Fraction(1, 100) and low > 0
        rows.append(dict(run=i, g1=g1[i], g8=g8[i], g8_gain=float(gain), low=low, high=high, random_f1=float(np.mean([f1(f"random{k}") for k in range(5)])),
                         **{f"{a}_f1": float(f1(a)) for a in ("chosen", "old13", "labels_only", "zero")}, **core.rates(d[target, seed, "final"]["counts"]),
                         **{f"no_copies_{k}": v for k, v in core.rates(d[target, seed, "final"]["no_copies"]).items()}))
    pd.DataFrame(rows).to_csv(OUT / "gates.csv", index=False)
    result = dict(g1=c1.gate(c1.IDS, g1), g8=c1.gate(c1.IDS, g8), g1_runs=sum(g1.values()), g8_runs=sum(g8.values()))
    (OUT / "gates_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(result, pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    check_plan()
    step = sys.argv[1]
    if step == "choose":
        choose()
    elif step == "freeze":
        freeze()
    elif step == "gates":
        check_frozen()
        Parallel(n_jobs=2)(delayed(gate_run)(i) for i in c1.IDS)
    elif step == "judge":
        check_frozen()
        judge()
