"""usage: campaign.py share NETWORK | choose | freeze | gates | judge   (docs/G1_G8_PLAN_C2.md, steps 3 to 6)"""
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
import core  # noqa: E402
from core import c1, engine  # noqa: E402

HERE, ROOT, ALL = core.HERE, core.ROOT, list(range(13))
OUT = ROOT / "results/g1g8_v2/c2"
CHOOSE_SEEDS = (11, 22, 42)
SCALE, NOVEL = {"M1": False, "M2": True, "M3": True}, {"M1": False, "M2": False, "M3": True}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_plan():
    assert (HERE / "plan.sha256").read_text().split()[0] == sha(ROOT / "docs/G1_G8_PLAN_C2.md"), "the approved plan was changed"


# Step 3: the four external networks take turns as the new network -------------------------------------------------
def turn(target, seed):
    path = OUT / "choose" / f"{target}_{seed}.json"
    if path.exists():
        return
    t, rng = core.external(target), np.random.default_rng([seed, 75])
    lane = pd.util.hash_array(t["group"] ^ np.uint64(seed * 7919 + 1)) % 10 < 1
    pool, rest = np.flatnonzero(lane), np.flatnonzero(~lane)
    lab, test = rng.choice(pool, 500, replace=False), rng.choice(rest, min(len(rest), 100000), replace=False)
    y, yt = t["y"][lab], t["y"][test]
    chosen = core.consistent(core.directions(target, seed))
    rows = []
    for method in core.METHODS:
        ref = core.reference(t["x"][pool[:20000]]) if SCALE[method] else None
        see = (lambda v: core.scaled(v, ref)) if SCALE[method] else (lambda v: v)
        source, valid = core.pooled_source(target, seed, SCALE[method])
        xl, xt = see(t["x"][lab]), see(t["x"][test])
        for name, columns in (("all", ALL), ("chosen", chosen)):
            zero = core.fit_zero(source, valid, columns, NOVEL[method], seed)
            state = core.fit_labelled(xl, y, source, columns, NOVEL[method], seed)
            for arm, (d, cut) in dict(zero=zero, labelled=state or zero).items():
                c = engine.confusion(yt, d.score(xt) >= cut)
                rows.append(dict(target=target, seed=seed, method=method, features=name, arm=arm, columns=columns, fallback=state is None,
                                 labelled_attacks=int(y.sum()), counts=c, **core.rates(c)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    print("turn", target, seed, flush=True)


def pick_method(d):
    """Highest worst-network macro-F1. d: one row per target, seed and method (all features, labelled)."""
    worst = d.groupby(["method", "target"]).macro_f1.mean().groupby("method").min().reindex(core.METHODS)
    return str(worst.idxmax()), worst.to_dict()


def early_stop(d, method):
    m = d[(d.method == method) & (d.arm == "labelled")]
    full, sub = (m[m.features == f].groupby("target")[["recall", "fpr", "macro_f1"]].mean() for f in ("all", "chosen"))
    g1 = (full.recall >= 0.80) & (full.fpr <= 0.05)
    gain = sub.macro_f1 - full.macro_f1
    return dict(g1_networks=g1.to_dict(), g8_gain=gain.to_dict(), g1_ok=bool(g1.sum() >= 3), g8_ok=bool((gain > 0.01).sum() >= 3))


def choose():
    Parallel(n_jobs=2)(delayed(turn)(t, s) for t in core.EXTERNAL for s in CHOOSE_SEEDS)
    d = pd.DataFrame([r for f in sorted((OUT / "choose").glob("*.json")) for r in json.loads(f.read_text())])
    assert len(d) == 4 * 3 * 3 * 2 * 2
    d.drop(columns="counts").to_csv(OUT / "choose.csv", index=False)
    method, worst = pick_method(d[(d.features == "all") & (d.arm == "labelled")])
    stop = early_stop(d, method)
    result = dict(method=method, worst_network_macro_f1=worst, **stop, go_on=stop["g1_ok"] and stop["g8_ok"])
    result = json.loads(json.dumps(result, default=lambda v: v.item()))
    (OUT / "choice.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    print(d.groupby(["features", "arm", "method", "target"])[["recall", "fpr", "macro_f1"]].mean().round(3).to_string())


# Steps 5 and 6: one pass over CIC and UNSW ------------------------------------------------------------------------
FROZEN = ("research/g1_g8_c2/core.py", "research/g1_g8_c2/campaign.py", "research/g1_g8_c2/settings.json", "research/g1_g8_v2/engine.py",
          "research/g1_g8_v2/run.py", "docs/G1_G8_PLAN_C2.md", "results/g1g8_v2/c2/choice.json",
          *(f"results/g1g8_v2/c2/data/{n}.npz" for n in core.EXTERNAL))


def freeze():
    assert json.loads((OUT / "choice.json").read_text())["go_on"], "early stop: the gates may not be run"
    with (OUT / "freeze.json").open("x", encoding="utf-8") as f:
        json.dump({p: sha(ROOT / p) for p in FROZEN}, f, indent=1)


def check_frozen():
    assert json.loads((OUT / "choice.json").read_text())["go_on"], "early stop: the gates may not be run"
    assert all(sha(ROOT / p) == h for p, h in json.loads((OUT / "freeze.json").read_text()).items()), "changed after the freeze"


def replay(t, seed, source, valid, columns, scale, novelty, labels=True):
    """Time-ordered run: 10 batches of 50 labels from the annotation lane, one hour late, as arm A3 of campaign c1."""
    s, start = c1.settings(core.TREES), t["start"]
    spans = engine.blocks(start, s["warmup"], s["block"])
    broker = engine.Broker(t["y"], t["lane"], t["available"], s["budget"], s["delay"])
    rng = np.random.default_rng([seed, 41])
    zero = core.fit_zero(source, valid, columns, novelty, seed) if len(source[1]) else None
    state, used, ids, alarms, counts = zero, 0, [], [], []
    for number, (a, b) in enumerate(spans, 1):
        now = start[a]
        if scale:
            done = np.flatnonzero(t["available"] <= now)
            ref = core.reference(t["x"][done[np.linspace(0, len(done) - 1, min(len(done), 20000)).astype(int)]])
        see = (lambda v: core.scaled(v, ref)) if scale else (lambda v: v)
        have, truth = broker.released(now)
        if labels and len(have) != used:
            state, used = core.fit_labelled(see(t["x"][have]), truth, source, columns, novelty, seed) or state, len(have)
        where = np.flatnonzero(~t["lane"][a:b]) + a
        alarm = state[0].score(see(t["x"][where])) >= state[1] if state else np.zeros(len(where), bool)
        ids.append(where)
        alarms.append(alarm)
        counts.append(engine.confusion(t["y"][where], alarm))
        if labels and number <= 10:
            low = 0 if number == 1 else spans[number - 2][0]
            pool = low + np.flatnonzero(t["lane"][low:a] & (t["available"][low:a] <= now))
            pool = pool[~np.isin(pool, broker.queried)]
            broker.request(rng.choice(pool, min(50, len(pool)), replace=False), now)
    return dict(ids=np.concatenate(ids), alarm=np.concatenate(alarms), counts=counts, queried=broker.queried)


def gate_run(run_id):
    pair, seed = run_id.split(":")
    target, seed = pair.split(">")[1], int(seed)
    method = json.loads((OUT / "choice.json").read_text())["method"]
    scale, novelty = SCALE[method], NOVEL[method]
    chosen = core.consistent(core.directions(target, seed))
    t = c1.target_table(target, seed)
    rng = np.random.default_rng([seed, 76])
    arms = {"final": (ALL, {}, True), "zero": (ALL, {}, False), "chosen": (chosen, {}, True), "labels_only": (ALL, None, True)}
    arms |= {f"random{i}": (sorted(rng.choice(13, len(chosen), replace=False).tolist()), {}, True) for i in range(5)}
    if target == "unsw":
        arms["no_toniot"] = (ALL, dict(leave_out=("toniot",)), True)
    for arm, (columns, kw, labels) in arms.items():
        path = OUT / "gates" / f"{target}_{seed}_{arm}.json"
        if path.exists():
            continue
        source, valid = core.pooled_source(target, seed, scale, **(kw or {}))
        if kw is None:
            source = source[0][:0], source[1][:0]
        r = replay(t, seed, source, valid, columns, scale, novelty, labels)
        y, clean = t["y"][r["ids"]], ~np.isin(t["key"][r["ids"]], t["key"][r["queried"]])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), rows=t["row"][r["ids"]], alarm=r["alarm"], queried=t["row"][r["queried"]])
        path.write_text(json.dumps(dict(target=target, seed=seed, arm=arm, columns=columns, counts=engine.confusion(y, r["alarm"]),
                                        no_copies=engine.confusion(y[clean], r["alarm"][clean]), blocks=r["counts"],
                                        labelled=len(r["queried"]), labelled_attacks=int(t["y"][r["queried"]].sum()))), encoding="utf-8")
        print(run_id, arm, flush=True)


def judge():
    d = {(r["target"], r["seed"], r["arm"]): r for r in (json.loads(f.read_text()) for f in (OUT / "gates").glob("*.json"))}
    g1, g8, rows = {}, {}, []
    for i in c1.IDS:
        target, seed = i.split(">")[1].split(":")[0], int(i.split(":")[1])
        get = lambda arm: d[target, seed, arm]
        f1 = lambda arm: engine.macro_f1(*get(arm)["counts"])
        g1[i] = bool(engine.g1_passes(*get("final")["counts"])) and f1("final") > f1("zero")
        gain = f1("chosen") - f1("final")
        low, high = engine.gain_interval(get("chosen")["blocks"], get("final")["blocks"], 2000, 7)
        g8[i] = gain > Fraction(1, 100) and low > 0
        rows.append(dict(run=i, g1=g1[i], g8=g8[i], g8_gain=float(gain), low=low, high=high, columns=get("chosen")["columns"],
                         random_f1=float(np.mean([f1(f"random{k}") for k in range(5)])), chosen_f1=float(f1("chosen")),
                         labels_only_f1=float(f1("labels_only")), zero_f1=float(f1("zero")), **core.rates(get("final")["counts"]),
                         **{f"no_copies_{k}": v for k, v in core.rates(get("final")["no_copies"]).items()}))
    pd.DataFrame(rows).to_csv(OUT / "gates.csv", index=False)
    result = dict(g1=c1.gate(c1.IDS, g1), g8=c1.gate(c1.IDS, g8), g1_runs=sum(g1.values()), g8_runs=sum(g8.values()))
    (OUT / "gates_result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(result, pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    check_plan()
    step = sys.argv[1]
    if step == "share":
        core.share(sys.argv[2])
    if step == "choose":
        choose()
    elif step == "freeze":
        freeze()
    elif step == "gates":
        check_frozen()
        Parallel(n_jobs=3)(delayed(gate_run)(i) for i in c1.IDS)
    elif step == "judge":
        check_frozen()
        judge()
