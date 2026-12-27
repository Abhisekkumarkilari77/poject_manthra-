"""usage: run.py inventory NAME | develop g1|g8 | report"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "src")]
import engine  # noqa: E402

CFG = json.loads((HERE / "config/protocol.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/g1g8_v2/recovery_c1"
IDS = [f"{s}>{t}:{k}" for s, t in CFG["runs"]["directions"] for k in CFG["runs"]["seeds"]]
_cache: dict = {}


def gate(expected, results):
    """True only when exactly the 12 registered runs are present and all pass; None if one is undefined."""
    if len(expected) != 12 or len(set(expected)) != 12 or set(results) != set(expected):
        raise ValueError("the gate needs exactly the 12 registered runs")
    if any(v is None for v in results.values()):
        return None
    return all(results.values())


def gain_passes(gain: Fraction, low: float) -> bool:
    return gain > Fraction(1, 100) and low > 0


def table(name):
    """Open-group flows of one dataset in time order. Holdout flows are dropped before anything is read."""
    if name not in _cache:
        from xids import final
        from xids.features import features
        d = pd.read_parquet(ROOT / f"results/xids/data/{name}.parquet")
        y = final.dev_labels(name)
        keep = np.flatnonzero(~final.is_holdout(name))
        start = (d.time.to_numpy()[keep] - np.datetime64("1970-01-01")) / np.timedelta64(1, "s")
        keep = keep[np.lexsort((keep, start))]
        assert set(np.unique(y[keep])) <= {0, 1}
        start = (d.time.to_numpy()[keep] - np.datetime64("1970-01-01")) / np.timedelta64(1, "s")
        primitives = d[["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]].to_numpy()[keep]
        _cache[name] = dict(x=features(primitives), y=y[keep], start=start, group=d.group.to_numpy(np.uint64)[keep], row=keep,
                            available=start + primitives[:, 0] + (60 if name == "cic" else 0),
                            key=pd.util.hash_pandas_object(d[["fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]].iloc[keep],
                                                           index=False).to_numpy())
    return _cache[name]


def target_table(name, seed):
    t = dict(table(name))
    mixed = pd.util.hash_array(t["group"] ^ np.uint64(seed * 7919 + 1))
    t["lane"] = mixed % 10 < CFG["stream"]["annotation_lane_tenths"]
    return t


def source_rows(name, seed):
    from xids import final
    rows = final.rows(name, seed)
    d, t = pd.read_parquet(ROOT / f"results/xids/data/{name}.parquet"), table(name)
    where = np.full(len(d), -1)
    where[t["row"]] = np.arange(len(t["row"]))
    pick = np.random.default_rng([seed, 8]).choice(len(rows["train"]), CFG["budget"]["source_rows"], replace=False)
    train, valid = where[rows["train"][pick]], where[rows["validation"]]
    assert (train >= 0).all() and (valid >= 0).all()
    return (t["x"][train], t["y"][train]), (t["x"][valid], t["y"][valid]), (t["x"][where[rows["train"]]], t["y"][where[rows["train"]]])


def replay(t, source, queries, seed, warmup, block, delay, budget, rate, trees, jobs=2, columns=None, scale=None,
           cautious=None, zero=None, oracle=0, choose=None):
    """One run. `queries` maps a block number (from 1) to labels asked at its start from the block before it.

    zero: (model, threshold) used until labels arrive. scale: (source reference, settings) for relative features.
    choose: (function(labelled x, labelled y) -> columns, labels needed) picked once, when enough labels are out.
    """
    x, start = t["x"], t["start"]
    spans = engine.blocks(start, warmup, block)
    broker = engine.Broker(t["y"], t["lane"], t["available"], budget, delay)
    rng = np.random.default_rng([seed, 41])
    xs, ys = source
    columns = list(range(x.shape[1])) if columns is None else list(columns)
    ids, alarms, scores, states = [], [], [], []
    state = None
    if oracle:
        pool = np.flatnonzero(t["lane"])
        lab = np.r_[rng.choice(pool[t["y"][pool] == 1], oracle // 2, replace=False),
                    rng.choice(pool[t["y"][pool] == 0], oracle - oracle // 2, replace=False)]
    used = 0
    for number, (a, b) in enumerate(spans, 1):
        now = start[a]
        done = t["available"] <= now
        history = x[done] if scale else None
        see = (lambda v: engine.relative(v, scale[0], history, scale[1])) if scale else (lambda v: v)
        if oracle:
            have, truth = lab, t["y"][lab]
        else:
            have, truth = broker.released(now)
        if choose and len(have) >= choose[1]:
            columns, choose = list(choose[0](x[have], truth)), None
            used = -1
        if len(have) and (len(have) != used or scale):
            fitted = engine.fit_pooled(see(x[have])[:, columns], truth, scale_source(xs, scale)[:, columns], ys, seed, trees, rate,
                                       jobs, cautious) if not (scale and len(have) == used) else None
            if fitted:
                state, used = fitted, len(have)
        part = see(x[a:b])
        keep = ~t["lane"][a:b]
        where = np.flatnonzero(keep) + a
        if state is None:
            model, cut = zero if zero else fit_zero(scale_source(xs, scale)[:, columns], ys, None, seed, trees, rate, jobs)
            if not zero:
                zero = (model, cut)
        else:
            model, cut = state
        score = engine.alarm_score(model, part[keep][:, columns])
        ids.append(where)
        alarms.append(score >= cut)
        scores.append(score.astype(np.float32))
        states.append(dict(block=number, begins=engine.day_text(now), labels=used if used > 0 else 0, threshold=float(cut),
                           evaluated=len(where), counts=engine.confusion(t["y"][where], score >= cut)))
        count = queries.get(number, 0)
        if count:
            low = 0 if number == 1 else spans[number - 2][0]
            pool = low + np.flatnonzero(t["lane"][low:a] & (t["available"][low:a] <= now))
            pool = pool[~np.isin(pool, broker.queried)]
            broker.request(rng.choice(pool, min(count, len(pool)), replace=False), now)
    return dict(ids=np.concatenate(ids), alarm=np.concatenate(alarms), score=np.concatenate(scores), states=states, spans=spans,
                queried=lab if oracle else broker.queried, used=len(lab) if oracle else max(used, 0), columns=columns,
                last=state if state else zero)


def scale_source(xs, scale):
    return engine.relative(xs, scale[0], xs[:0], scale[1]) if scale else xs


def fit_zero(xs, ys, valid, seed, trees, rate, jobs):
    """Source-only detector; threshold from source normals (validation rows when given)."""
    model = engine.forest(xs, ys, None, trees, seed, jobs)
    xv, yv = valid if valid else (xs, ys)
    return model, float(np.quantile(engine.alarm_score(model, xv[yv == 0]), 1 - rate)) + 1e-9


def settings(trees):
    s, b = CFG["stream"], CFG["budget"]
    return dict(warmup=s["warmup_flows"], block=s["block_flows"], delay=s["label_delay_s"], budget=b["labels_per_run"],
                rate=b["false_alarm_target"], trees=trees)


def save(gap, arm, run_id, t, out, extra=None):
    y = t["y"][out["ids"]]
    tp, fp, tn, fn = engine.confusion(y, out["alarm"])
    clean = ~np.isin(t["key"][out["ids"]], t["key"][out["queried"]])
    record = dict(gap=gap, arm=arm, run=run_id, tp=tp, fp=fp, tn=tn, fn=fn, labels_queried=len(out["queried"]),
                  labels_used=out["used"], attacks_in_labels=int(t["y"][out["queried"]].sum()), columns=out["columns"],
                  no_copies=engine.confusion(y[clean], out["alarm"][clean]), blocks=out["states"],
                  ids_sha256=hashlib.sha256(t["row"][out["ids"]].tobytes()).hexdigest(), **(extra or {}))
    path = OUT / gap / arm
    path.mkdir(parents=True, exist_ok=True)
    name = run_id.replace(">", "-").replace(":", "-")
    np.savez_compressed(path / f"{name}.npz", alarm=np.packbits(out["alarm"]))
    pair, seed = run_id.split(":")
    cohort = OUT / "cohorts" / f"{pair.split('>')[1]}-{seed}.npz"
    if not cohort.exists():
        cohort.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cohort, rows=t["row"][out["ids"]])
    (path / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    return record


def done(gap, arm, run_id):
    return (OUT / gap / arm / f"{run_id.replace('>', '-').replace(':', '-')}.json").exists()


def ceiling(y, score):
    """Best recall at no more than 5% false alarms with one threshold, chosen with the answers. Diagnostic only."""
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return float(tpr[fpr <= 0.05].max())


def g1_run(run_id):
    pair, seed = run_id.split(":")
    source, target = pair.split(">")
    seed = int(seed)
    todo = [a for a in CFG["g1_arms"] if not done("g1", a, run_id)]
    if not todo:
        return
    t = target_table(target, seed)
    (xs, ys), valid, _ = source_rows(source, seed)
    cfg = settings(CFG["model"]["g1"]["trees"])
    zero = fit_zero(xs, ys, valid, seed, cfg["trees"], cfg["rate"], 2)
    for arm in todo:
        spec = CFG["g1_arms"][arm]
        queries = {int(k): v for k, v in spec.get("queries", {}).items()}
        out = replay(t, (xs, ys), queries, seed, cautious=spec.get("cautious"), zero=zero, oracle=spec.get("oracle", 0), **cfg)
        model, _ = out["last"]
        y = t["y"][out["ids"]]
        final = engine.alarm_score(model, t["x"][out["ids"]])
        save("g1", arm, run_id, t, out, dict(ceiling_final_model=ceiling(y, final), auc_final_model=float(roc_auc_score(y, final))))
    print("g1", run_id, "done", flush=True)


def ranking(x_train, y_train, warmup, seed):
    """Source association times how often it survives resampling, minus a penalty for shift to unlabelled target flows."""
    rng = np.random.default_rng([seed, 57])
    strength = lambda i: np.array([abs(roc_auc_score(y_train[i], x_train[i, j]) - 0.5) for j in range(x_train.shape[1])])
    every = strength(np.arange(len(y_train)))
    top = np.zeros(x_train.shape[1])
    for _ in range(30):
        top += np.argsort(np.argsort(-strength(rng.integers(0, len(y_train), 5000)))) < 7
    q = np.linspace(0.1, 0.9, 9)
    spread = np.maximum(np.subtract(*np.quantile(x_train, [0.75, 0.25], axis=0)), 0.1)
    shift = np.abs(np.quantile(x_train, q, axis=0) - np.quantile(warmup, q, axis=0)).mean(axis=0) / spread
    return np.argsort(-(every * top / 30 - CFG["g8_arms"]["shift_penalty"] * shift), kind="stable"), every


def agreement(x_train, y_train):
    auc = lambda a, y: np.array([roc_auc_score(y, a[:, j]) - 0.5 for j in range(a.shape[1])])
    source = auc(x_train, y_train)

    def pick(x, y):
        if len(np.unique(y)) < 2:
            return range(x.shape[1])
        target = auc(x, y)
        agree = np.where(np.sign(source) == np.sign(target), np.minimum(np.abs(source), np.abs(target)), 0)
        keep = np.flatnonzero(agree >= 0.10)
        return keep if len(keep) else [int(np.argmax(agree))]

    return pick


def g8_arm_names():
    names = ["full", "full_rel", "agree"]
    for k in CFG["g8_arms"]["sizes"]:
        names += [f"sub{k}", f"sub{k}_rel", f"rand{k}"]
    return names


def g8_run(run_id):
    pair, seed = run_id.split(":")
    source, target = pair.split(">")
    seed = int(seed)
    todo = [a for a in g8_arm_names() if not done("g8", a, run_id)]
    if not todo:
        return
    t = target_table(target, seed)
    (xs, ys), valid, (x_train, y_train) = source_rows(source, seed)
    cfg = settings(CFG["model"]["g8"]["trees"])
    queries = {int(k): v for k, v in CFG["g1_arms"]["A2_10x50"]["queries"].items()}
    order, _ = ranking(x_train, y_train, t["x"][:cfg["warmup"]], seed)
    scale = (engine.source_reference(x_train), CFG["g8_arms"]["relative"])
    for arm in todo:
        kw = {}
        if arm.startswith(("sub", "rand")):
            k = int(arm.split("_")[0].lstrip("subrand"))
            kw["columns"] = sorted(np.random.default_rng([seed, k, 3]).choice(13, k, replace=False).tolist()
                                   if arm.startswith("rand") else order[:k].tolist())
        if arm.endswith("_rel"):
            kw["scale"] = scale
        if arm == "agree":
            kw["choose"] = (agreement(x_train, y_train), 100)
        columns = kw.get("columns", list(range(13)))
        check = (scale_source(valid[0], kw.get("scale"))[:, columns], valid[1])
        zero = fit_zero(scale_source(xs, kw.get("scale"))[:, columns], ys, check, seed, cfg["trees"], cfg["rate"], 2)
        out = replay(t, (xs, ys), queries, seed, zero=zero, **kw, **cfg)
        out["columns"] = [int(c) for c in out["columns"]]
        save("g8", arm, run_id, t, out)
    print("g8", run_id, "done", flush=True)


def develop(gap):
    Parallel(n_jobs=3)(delayed(g1_run if gap == "g1" else g8_run)(i) for i in IDS)


def inventory(name):
    """SHA-256 of every tracked file and every dataset file."""
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True, encoding="utf-8").split("\0")
    files = [ROOT / f for f in files if f and not f.startswith("research/")]
    files += sorted(p for p in (ROOT / "Data_sets").rglob("*") if p.is_file() and not p.name.startswith("vercel"))
    out = {}
    for path in files:
        if path.exists():
            with path.open("rb") as f:
                out[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    (OUT / "inventory").mkdir(parents=True, exist_ok=True)
    (OUT / f"inventory/protected_{name}.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    print(len(out), "files hashed")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "inventory":
        inventory(sys.argv[2])
    elif command == "develop":
        develop(sys.argv[2])
    elif command == "report":
        import report
        report.main()
