"""Phase 2: choose the recipe on the selection part, then the label curve.

Each job (setting, seed, label budget) writes one record and is skipped when the record exists, so a stopped run can be
started again.
"""
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import measure
import model as pretraining
import paths
import recipe
import run
import split
from paths import SETTINGS, load as load_file

WIDTHS = (25, 13)


def rates(tp, fp, tn, fn):
    return (tp / (tp + fn) if tp + fn else None, fp / (fp + tn) if fp + tn else None)


def job(setting, seed, budget, names, stage, fake=False, top="results"):
    path = paths.out(top, stage, f"{setting}_{seed}_{budget}.json")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if recipe.FAKE != fake:
        recipe.FAKE = fake
        recipe.load_net.cache_clear()
    engine = load_file("engine", "research/g1_g8_v2/engine.py")
    began = time.perf_counter()
    got = recipe.run_steps(names, setting, "T", seed, "selection" if setting in recipe.CHOOSE_ON else "report", budget=budget)
    net = recipe.load_net(recipe.PLAN[setting][0])
    out = {}
    for name, s in got.items():
        counts = measure.counts(net.y[s.rows], s.alarm)
        recall, false_alarms = rates(*counts)
        out[name] = dict(zip(("tp", "fp", "tn", "fn"), counts), macro_f1=float(engine.macro_f1(*counts)), recall=recall,
                         false_alarms=false_alarms, train_seconds=round(s.seconds, 3), thresholds=s.thresholds,
                         pseudo_labelled=len(s.pseudo_ids))
        np.savez_compressed(paths.out("data", "alarms", f"{stage}_{setting}_{name}_T_{seed}_{budget}.npz"),
                            rows=s.rows, p=s.p.astype(np.float32), alarm=s.alarm, batch=s.batch)
    last = next(iter(got.values())).steps[-1]
    if budget == SETTINGS["labels"] and top == "results":
        split.save_labels(paths.out("labels", f"{setting}_{stage}_T_{seed}.csv"), net, last)
    record = dict(setting=setting, seed=seed, budget=budget, labels=int(len(last.labelled)), recipes=out,
                  seconds=round(time.perf_counter() - began, 1))
    with open(path, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return record


def build_encoders():
    made = {}
    for width in WIDTHS:
        for seed in SETTINGS["seeds"]:
            encoder, scaler = recipe.encoder_for(seed, width)
            made[f"{seed}_{width}"] = round(float(encoder.loss), 5)
    return made


def run_jobs(jobs, stage, fake=False, top="results"):
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    began, records = time.perf_counter(), []
    with ProcessPoolExecutor(SETTINGS["workers"]) as pool:
        waiting = {pool.submit(job, *j, stage, fake, top): j for j in jobs}
        for done, future in enumerate(as_completed(waiting), 1):
            records.append(future.result())
            setting, seed, budget, _ = waiting[future]
            score = " ".join(f"{n} {r['macro_f1']:.3f}" for n, r in records[-1]["recipes"].items())
            print(f"{done:3d}/{len(jobs)} {setting:9s} seed {seed:3d} labels {budget:4d} | {score} | "
                  f"{(time.perf_counter() - began) / 60:.0f} min", flush=True)
    return sorted(records, key=lambda r: (r["budget"], r["setting"], r["seed"]))


def summary(runs):
    flat = [dict(recipe=n, setting=r["setting"], seed=r["seed"], macro_f1=v["macro_f1"])
            for r in runs for n, v in r["recipes"].items()]
    scores = recipe.recipe_scores(flat)
    return dict(winner=recipe.choose(flat, SETTINGS["tie"]), tie=SETTINGS["tie"],
                worst={n: min(v.values()) for n, v in scores.items()}, scores=scores)


def curve_names(winner):
    return ("R1",) if winner == "R1" else ("R1", winner)


def curve_rows(records, names):
    rows = []
    for r in records:
        for name, v in r["recipes"].items():
            if name in names:
                recall, false_alarms = rates(v["tp"], v["fp"], v["tn"], v["fn"])
                rows.append(dict(recipe=name, labels=r["budget"], setting=r["setting"], seed=r["seed"], recall=recall,
                                 false_alarms=false_alarms, macro_f1=v["macro_f1"], train_seconds=v["train_seconds"]))
    return sorted(rows, key=lambda x: (x["recipe"], x["labels"], x["setting"], x["seed"]))


def _jobs(budget, names):
    return [(s, k, budget, names) for s in recipe.CHOOSE_ON for k in SETTINGS["choose_seeds"]]


def choose():
    for name in ("cic", "unsw"):  # fail here, not hours in, if the real labels do not load
        recipe.load_net(name)
    with open(paths.out("results", "encoders.json"), "w", encoding="utf-8") as f:
        json.dump(build_encoders(), f, indent=1)
    recipe.load_net.cache_clear()
    runs = run_jobs(_jobs(SETTINGS["labels"], recipe.NAMES), "choose")
    chosen = summary(runs)
    path = paths.out("results", "recipe.json")
    if path.is_file():
        assert json.loads(path.read_text(encoding="utf-8"))["winner"] == chosen["winner"], "the saved winner differs"
    else:
        with open(path, "x", encoding="utf-8") as f:
            json.dump(dict(chosen, runs=runs), f, indent=1)
    print("winner:", chosen["winner"], {n: round(v, 4) for n, v in chosen["worst"].items()}, flush=True)
    names = curve_names(chosen["winner"])
    smaller = [j for b in SETTINGS["curve"] if b != SETTINGS["labels"] for j in _jobs(b, names)]
    rows = curve_rows(runs + run_jobs(smaller, "curve"), names)
    with open(paths.out("results", "label_curve.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"label curve: {len(rows)} rows", flush=True)


def trial():
    """All of phase 2 on made-up labels, one seed, plus the arms and networks that later phases use."""
    seed = SETTINGS["seeds"][0]
    recipe.FAKE = True
    recipe.load_net.cache_clear()
    build_encoders()
    began = time.perf_counter()
    records = run_jobs([(s, seed, SETTINGS["labels"], recipe.NAMES) for s in recipe.CHOOSE_ON] +
                       [("cic2unsw", seed, 500, ("R1", "R4")), ("nidd", seed, SETTINGS["labels"], ("R5",))],
                       "trial2", fake=True, top="data")
    wall = time.perf_counter() - began
    worst = 0.0
    for r in records:
        for name, v in r["recipes"].items():
            gap = abs((v["recall"] or 0) - (v["false_alarms"] or 0))
            worst = max(worst, gap)
            print(f"{r['setting']:9s} {name} labels {r['labels']:4d} recall {v['recall']:.3f} false alarms {v['false_alarms']:.3f}"
                  f" pseudo {v['pseudo_labelled']}")
    for setting, arm in (("cic2unsw", "W"), ("cic2unsw", "Z"), ("hikari", "W")):
        s = recipe.run_steps(["R5"], setting, arm, seed, "report")["R5"]
        net = recipe.load_net(recipe.PLAN[setting][0])
        recall, false_alarms = rates(*measure.counts(net.y[s.rows], s.alarm))
        worst = max(worst, abs(recall - false_alarms))
        print(f"{setting:9s} R5 arm {arm} scored {len(s.rows):7d} recall {recall:.3f} false alarms {false_alarms:.3f}")
    print(f"largest |recall - false alarms|: {worst:.3f} (expected at most 0.03)")
    seconds = run._seconds()
    print(f"trial jobs took {wall / 60:.1f} min; seconds per unit:", {k: round(v, 2) for k, v in seconds.items()})
    total = 0.0
    for phase, units in run.fit_units().items():
        h = run.hours(units, seconds, SETTINGS["workers"])
        total += h
        print(f"phase {phase}: about {h:.1f} hours")
    print(f"phases 2 to 5: about {total:.0f} hours")
