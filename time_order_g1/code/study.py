"""PLAN.md in one run. usage: study.py trial NETWORK | lock | prepare | choose | final | judge

trial   : made-up labels, no label file is opened. For finding mistakes before the lock.
prepare : opens the labels of the used networks; saves source samples and the two streams in time order.
choose  : step 3, detector version D1 or D2. final: step 4, 12 runs with arms A to F. judge: applies the pass mark.
"""
import hashlib
import importlib.util
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load("g1g8_c2_core", "research/g1_g8_c2/core.py")  # Detector (with the "unlike normal" score) and fit_zero
earlier = load("label_choice_run", "label_choice_g1/code/run.py")  # labels of the three external networks, host rule
engine, reach = core.engine, earlier.reach
from src.xids.features import features  # noqa: E402

SET = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
OUT, DATA = HERE / "results", HERE / "data"
NETWORKS = (*SET["tested"], *SET["choose_on"])
VERSIONS = {"D1": False, "D2": True}  # True: with the "unlike normal traffic" score
ARMS = tuple("ABCDEF")
RUNS = [(n, s) for n in SET["tested"] for s in SET["seeds"]]
LOCKED = [HERE / k for k in ("PLAN.md", "settings.json", "code/study.py", "checks/check_study.py")] + [ROOT / k for k in (
    "research/g1_g8_c2/core.py", "research/g1_g8_v2/engine.py", "research/g1_g8_v2/run.py", "research/g1_g8_v2/config/protocol.json",
    "label_choice_g1/code/run.py", "label_choice_g1/code/choose.py", "label_choice_g1/settings.json", "context_g1_g8/code/reach.py",
    "context_g1_g8/code/reach_one_class.py", "src/xids/features.py", "src/xids/final.py", "configs/xids_final.yaml",
    *(f"context_g1_g8/data/{n}.npz" for n in NETWORKS), *(f"label_choice_g1/results/choice_{n}.npz" for n in SET["choose_on"]),
    *(f"results/xids/data/{n}{k}" for n in SET["tested"] for k in (".parquet", "_family.parquet", "_y.npy")))] + [
    earlier.LABELS[n] for n in SET["choose_on"]]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked():
    for k, v in json.loads((OUT / "lock.json").read_text(encoding="utf-8")).items():
        assert sha(ROOT / k) == v, f"{k} was changed after the lock"


# Data -------------------------------------------------------------------------------------------------------------
def raw(name):
    """Everything except labels, in the order of the table. x: 13 old inputs, then the 12 counts."""
    with np.load(ROOT / f"context_g1_g8/data/{name}.npz") as z:
        t = {k: z[k] for k in z.files if k != "relative"}
    t["x"] = np.c_[features(t["p"]), t.pop("plain")].astype(np.float32)
    return t


def truth(name, t, fake=False):
    """(0 or 1, attack type) of every flow. CIC and UNSW: open groups only, sealed labels stay masked."""
    if fake:
        r = np.random.default_rng([NETWORKS.index(name), 9])
        y = (r.random(len(t["minute"])) < 0.2).astype(int)
        return y, np.where(y == 1, r.choice(["made_up_1", "made_up_2"], len(y)), "Normal")
    if name in SET["choose_on"]:
        return earlier.labels(name, t)
    from src.xids import final
    assert not final.is_holdout(name)[t["row"]].any()
    y = final.dev_labels(name)[t["row"]]
    family = pd.read_parquet(ROOT / f"results/xids/data/{name}_family.parquet").family.to_numpy()[t["row"]]
    assert set(np.unique(y)) == {0, 1}
    return y, family.astype(str)


def source_rows(y, name, seed):
    """(training rows, half normal and half attack; other normal rows for the threshold of the source-only detector)."""
    r, n, m = np.random.default_rng([seed, NETWORKS.index(name), 501]), SET["source_flows_per_class"], SET["source_check_normals"]
    normal, attack = (r.permutation(np.flatnonzero(y == c)) for c in (0, 1))
    assert len(normal) >= n + m and len(attack) >= n, f"{name}: too few flows of one class"
    return np.r_[normal[:n], attack[:n]], normal[n:n + m]


def in_time(name, t):
    """The stream in order of start time. `ready`: when the flow and the minutes its counts use are over."""
    time_ = pd.read_parquet(ROOT / f"results/xids/data/{name}.parquet", columns=["time"]).time.to_numpy()[t["row"]]
    start = (time_ - np.datetime64("1970-01-01")) / np.timedelta64(1, "s")
    ready = (t["minute"].astype(np.int64) + 1) * 60.0 + (60 if name == "cic" else 0)  # CIC start times are cut to the minute
    order = np.lexsort((t["row"], start))
    copy = pd.util.hash_pandas_object(pd.DataFrame(t["p"][:, 1:]), index=False).to_numpy()  # packets, bytes, protocol
    return order, {k: v[order] for k, v in dict(start=start, ready=ready, copy=copy, **{k: t[k] for k in ("x", "sender", "receiver", "group")}).items()}


def prepare(folder, fake=False, streams=SET["tested"], seeds=SET["seeds"]):
    folder.mkdir()
    for name in NETWORKS:
        t = raw(name)
        y, family = truth(name, t, fake)
        for seed in seeds:
            rows, check = source_rows(y, name, seed)
            np.savez(folder / f"source_{name}_{seed}.npz", x=t["x"][rows], y=y[rows], check=t["x"][check])
        if name in streams:
            order, stream = in_time(name, t)
            for k, v in (stream | dict(y=y[order], family=family[order].astype("U20"))).items():
                np.save(folder / f"{name}_{k}.npy", v)
        print(name, "prepared", flush=True)


def stream_of(name, folder):
    return {k: np.load(folder / f"{name}_{k}.npy", mmap_mode="r") if k == "x" else np.load(folder / f"{name}_{k}.npy")
            for k in ("x", "start", "ready", "copy", "sender", "receiver", "group", "y", "family")}


def sources_for(target):
    return [n for n in NETWORKS if n != target]


def sources(target, seed, folder):
    """((x, y), (normal flows for a threshold, zeros)) of the four other networks."""
    parts = []
    for name in sources_for(target):
        with np.load(folder / f"source_{name}_{seed}.npz") as z:
            parts.append((z["x"], z["y"], z["check"]))
    x, y, check = (np.concatenate(v) for v in zip(*parts))
    return (x, y), (check, np.zeros(len(check), int))


# Detector and time order ------------------------------------------------------------------------------------------
def fit(x, y, source, columns, novelty, seed):
    """(detector, threshold from the arrived normal labels), or None when they cannot support one."""
    if (y == 0).sum() < SET["fewest_normals"] or not (y.any() or len(source[1])):
        return None
    make = lambda i: core.Detector(columns, novelty, seed).fit(x[i], y[i], *source)
    folds = (StratifiedKFold if np.bincount(y, minlength=2).min() >= 5 else KFold)(5, shuffle=True, random_state=seed)
    held_out = np.zeros(len(y))
    for a, b in folds.split(x, y):
        held_out[b] = make(a).score(x[b])
    cut = engine.cautious_cut(held_out[y == 0], SET["threshold_error"])
    return None if cut is None else (make(np.arange(len(y))), cut)


def lane_of(group, seed):
    """The 10% of flow groups whose labels may be asked. They are never scored."""
    return pd.util.hash_array(group ^ np.uint64(seed * 7919 + 1)) % 10 < 1


def schedule(t, lane, seed):
    """Label requests [(time, rows)] and what is scored after each arrival [(from, to)]. Uses times only, no label."""
    start, ready = t["start"], t["ready"]
    begins = [a for a, _ in engine.blocks(start, SET["warmup_flows"], SET["block_flows"])]
    asks = [(start[begins[0]] - SET["delay_s"], SET["first_batch"])] + [(start[a], SET["batch"]) for a in begins]
    r, previous, requests = np.random.default_rng([seed, 601]), -np.inf, []
    for when, n in asks:
        pool = np.flatnonzero(lane & (ready <= when) & (ready > previous))
        requests.append((when, r.choice(pool, min(n, len(pool)), replace=False)))
        previous = when
    edges = [int(np.searchsorted(start, when + SET["delay_s"], "left")) for when, _ in requests] + [len(start)]
    assert edges[0] == begins[0]  # nothing is scored before the first labels arrive
    return requests, list(zip(edges[:-1], edges[1:]))


def replay(t, lane, requests, parts, source, zero, columns, novelty, seed):
    """Labels arrive one delay after the request; from then on a refitted detector scores the flows that start."""
    broker = engine.Broker(t["y"], lane, t["ready"], SET["budget"], SET["delay_s"])
    for when, rows in requests:
        broker.request(rows, when)
    state, out = zero, []
    for (when, _), (a, b) in zip(requests, parts):
        where = a + np.flatnonzero(~lane[a:b])
        if not len(where):
            continue
        have, y = broker.released(when + SET["delay_s"])
        new = fit(t["x"][have], y, source, columns, novelty, seed)
        state = new or state
        alarm = state[0].score(t["x"][where]) >= state[1] if state else np.zeros(len(where), bool)
        out.append(dict(rows=where, alarm=alarm, have=have, begins=float(when + SET["delay_s"]), refitted=bool(new), threshold=float(state[1]) if state else None))
    return out


# Measuring --------------------------------------------------------------------------------------------------------
def measure(t, out):
    """Counts of one arm: all scored flows, without near copies of labelled flows, by attack type, by attacker, by day."""
    rows, alarm = (np.concatenate([p[k] for p in out]) for k in ("rows", "alarm"))
    y, family = t["y"][rows], t["family"][rows]
    asked = out[-1]["have"]
    seen = np.concatenate([np.isin(t["family"][p["rows"]], np.unique(t["family"][p["have"]][t["y"][p["have"]] == 1])) for p in out])
    met = np.concatenate([np.isin(t["sender"][p["rows"]], np.unique(t["sender"][p["have"]][t["y"][p["have"]] == 1])) for p in out])
    attack, clean = y == 1, ~np.isin(t["copy"][rows], t["copy"][asked])
    pair = lambda m: [int(m.sum()), int(alarm[m].sum())]
    day = t["start"][rows] // 86400
    return dict(counts=engine.confusion(y, alarm), without_copies=engine.confusion(y[clean], alarm[clean]), labels=len(asked), label_attacks=int(t["y"][asked].sum()),
                types={str(f): dict(labelled=pair(attack & (family == f) & seen), not_yet=pair(attack & (family == f) & ~seen)) for f in np.unique(family[attack])},
                type_labelled=pair(attack & seen), type_not_yet=pair(attack & ~seen), new_attackers=pair(attack & ~met),
                days={str(pd.to_datetime(d, unit="D").date()): engine.confusion(y[day == d], alarm[day == d]) for d in np.unique(day)},
                parts=[dict(begins=engine.day_text(p["begins"]), labels=len(p["have"]), label_attacks=int(t["y"][p["have"]].sum()), refitted=p["refitted"],
                            threshold=p["threshold"], counts=engine.confusion(t["y"][p["rows"]], p["alarm"])) for p in out]), clean


def host_rule(t, out):
    """Highest recall of a rule that only remembers which hosts attacked, with its best threshold (an upper limit)."""
    score = np.concatenate([reach.name_tag(t, p["have"], p["rows"]) for p in out])
    return reach.best_recall(t["y"][np.concatenate([p["rows"] for p in out])], score, SET["false_alarms"])[0]


def one(name, seed, version, folder, save=None):
    """All six arms of one final run."""
    began, novelty, t = time.time(), VERSIONS[version], stream_of(name, folder)
    lane, every, old = lane_of(t["group"], seed), list(range(t["x"].shape[1])), list(range(SET["old_inputs"]))
    source, check = sources(name, seed, folder)
    none = source[0][:0], source[1][:0]
    requests, parts = schedule(t, lane, seed)
    few = [(when, rows[:len(rows) // SET["arm_c_divides_batches_by"]]) for when, rows in requests]
    zero = core.fit_zero(source, check, every, novelty, seed)
    out = dict(A=replay(t, lane, requests, parts, source, zero, every, novelty, seed),
               B=replay(t, lane, requests, parts, source, core.fit_zero(source, check, old, novelty, seed), old, novelty, seed),
               C=replay(t, lane, few, parts, source, zero, every, novelty, seed),
               D=replay(t, lane, requests, parts, none, None, every, novelty, seed))
    rows = np.concatenate([p["rows"] for p in out["A"]])
    anywhere = np.random.default_rng([seed, 602]).choice(np.flatnonzero(lane), SET["budget"], replace=False)
    whole = fit(t["x"][anywhere], t["y"][anywhere], source, every, novelty, seed)
    for arm, state, have in (("E", whole or zero, anywhere), ("F", zero, anywhere[:0])):
        alarm = np.concatenate([state[0].score(t["x"][i]) >= state[1] for i in np.array_split(rows, 10)])
        out[arm] = [dict(rows=rows, alarm=alarm, have=have, begins=float(t["start"][rows[0]]), refitted=arm == "E", threshold=float(state[1]))]
    record, clean = dict(network=name, seed=seed, version=version, arms={}), {}
    for arm in ARMS:
        assert (np.concatenate([p["rows"] for p in out[arm]]) == rows).all()
        record["arms"][arm], clean[arm] = measure(t, out[arm])
    alarms = {arm: np.concatenate([p["alarm"] for p in out[arm]]) for arm in ARMS}
    record["F_without_copies_of_A"] = engine.confusion(t["y"][rows][clean["A"]], alarms["F"][clean["A"]])
    record["host_rule_recall"], record["seconds"] = host_rule(t, out["A"]), round(time.time() - began)
    if save:
        np.savez_compressed(save / f"alarms_{name}_{seed}.npz", rows=rows, asked=np.concatenate([r for _, r in requests]), anywhere=anywhere,
                            **{arm: np.packbits(a) for arm, a in alarms.items()})
        with (save / f"run_{name}_{seed}.json").open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
    print(name, seed, {a: [round(v, 3) for v in rates(record["arms"][a]["counts"])[:2]] for a in ARMS}, record["seconds"], "s", flush=True)
    return record


# Step 3: D1 or D2 -------------------------------------------------------------------------------------------------
def choose_one(name, seed, folder):
    """Every attack type with enough scored flows takes a turn without any label."""
    t = raw(name)
    y, family = truth(name, t)
    with np.load(ROOT / f"label_choice_g1/results/choice_{name}.npz") as z:
        ours, scored = z[f"random_{seed}"], z[f"scored_{seed}"]
    source, check = sources(name, seed, folder)
    every, rows = list(range(t["x"].shape[1])), []
    ys, types = y[scored], family[scored]
    for version, novelty in VERSIONS.items():
        zero = core.fit_zero(source, check, every, novelty, seed)
        for kind, n in zip(*np.unique(types[ys == 1], return_counts=True)):
            if n < SET["least_flows_of_a_type"]:
                continue
            a = ours[~((y[ours] == 1) & (family[ours] == kind))]
            new = fit(t["x"][a], y[a], source, every, novelty, seed)
            alarm = (new or zero)[0].score(t["x"][scored]) >= (new or zero)[1]
            rows.append(dict(network=name, seed=seed, version=version, type=str(kind), flows=int(n), labels=len(a), normal_labels=int((y[a] == 0).sum()), refitted=bool(new),
                             recall=float(alarm[(ys == 1) & (types == kind)].mean()), false_alarms=float(alarm[ys == 0].mean())))
    print(name, seed, "chosen on", flush=True)
    return rows


def pick(rows):
    """More networks with a mean false alarm rate within the limit wins; then mean recall; within the margin the simpler D1."""
    d = pd.DataFrame(rows).groupby(["version", "network"])[["false_alarms", "recall"]].mean()
    kept = {v: int((d.loc[v].false_alarms <= SET["false_alarms"]).sum()) for v in VERSIONS}
    recall = {v: float(d.loc[v].recall.mean()) for v in VERSIONS}
    best = max(kept, key=kept.get) if kept["D1"] != kept["D2"] else "D2" if recall["D2"] > recall["D1"] + SET["equal_recall_margin"] else "D1"
    return dict(version=best, networks_within_limit=kept, mean_recall_on_removed_types=recall,
                by_network={f"{v} {n}": dict(false_alarms=float(r.false_alarms), recall=float(r.recall)) for (v, n), r in d.iterrows()})


# Pass mark --------------------------------------------------------------------------------------------------------
def rates(counts):
    tp, fp, tn, fn = counts
    return tp / max(tp + fn, 1), fp / max(fp + tn, 1), float(engine.macro_f1(*counts))


def passes(counts, source_only):
    return bool(engine.g1_passes(*counts)) and engine.macro_f1(*counts) > engine.macro_f1(*source_only)


def verdict(records):
    assert sorted((r["network"], r["seed"]) for r in records) == sorted(RUNS), "the mark needs exactly the 12 runs"
    ok = {arm: [passes(r["arms"][arm]["counts"], r["arms"]["F"]["counts"]) for r in records] for arm in "ABCDE"}
    clean = [passes(r["arms"]["A"]["without_copies"], r["F_without_copies_of_A"]) for r in records]
    hosts = [r["host_rule_recall"] >= 0.80 for r in records]
    met = all(ok["A"])
    return dict(passed=met, weak=bool(not all(clean) or all(hosts)) if met else None, runs_passed={k: sum(v) for k, v in ok.items()},
                by_network={n: {k: sum(p for p, r in zip(v, records) if r["network"] == n) for k, v in ok.items()} for n in SET["tested"]},
                passed_without_copies=sum(clean), host_rule_passes=sum(hosts),
                meaning="met in development" if met else "works only when labels cover the whole period" if all(ok["E"]) else "both fail")


def many(task, jobs):
    """Side by side in separate processes. The first error stops the step."""
    with ProcessPoolExecutor(SET["workers"]) as pool:
        return [f.result() for f in [pool.submit(task, *job) for job in jobs]]


def main(step, name=None):
    began = time.time()
    if step == "trial":
        folder = HERE / f"trial/{name}"
        folder.parent.mkdir(exist_ok=True)
        core.TREES = 40  # a fifth of the trees, to be quick
        prepare(folder, fake=True, streams=[name], seeds=[11])
        one(name, 11, "D2", folder)
        return shutil.rmtree(folder)
    if step == "lock":
        with (OUT / "lock.json").open("x", encoding="utf-8") as f:
            json.dump({k.relative_to(ROOT).as_posix(): sha(k) for k in LOCKED}, f, indent=1)
        return None
    locked()
    if step == "prepare":
        prepare(DATA)
    elif step == "choose":
        rows = sum(many(choose_one, [(n, s, DATA) for n in SET["choose_on"] for s in SET["choose_seeds"]]), [])
        with (OUT / "choice.json").open("x", encoding="utf-8") as f:
            json.dump(pick(rows) | dict(rows=rows), f, indent=1)
        print(json.dumps(pick(rows), indent=1))
    elif step == "final":
        version = json.loads((OUT / "choice.json").read_text(encoding="utf-8"))["version"]
        many(one, [(n, s, version, DATA, OUT) for n, s in RUNS if not (OUT / f"run_{n}_{s}.json").exists()])
    elif step == "judge":
        result = verdict([json.loads((OUT / f"run_{n}_{s}.json").read_text(encoding="utf-8")) for n, s in RUNS])
        (OUT / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
    return print(step, round(time.time() - began), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
