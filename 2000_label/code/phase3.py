"""Phase 3: the recipe phase 2 chose against its robust variant on the selection part, and which one is the final model.

Each job (setting, seed) writes one record and is skipped when the record exists, so a stopped run can be started again.
"""
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import measure
import paths
import phase2
import recipe
import robust as robustness
from paths import SETTINGS, load as load_file

NAME = robustness.NETWORK
VARIANTS = ("plain", "robust")


def _labels_are(fake):
    if recipe.FAKE != fake:
        recipe.FAKE = fake
        recipe.load_net.cache_clear()


def _replay(setting, seed, variant, arm="T", part="selection", keep=False):
    trainers = robustness.robust_trainers() if variant == "robust" else None
    return recipe.run_steps([NAME], setting, arm, seed, part, trainers=trainers, keep_models=keep)[NAME]


def job(setting, seed, stage, fake=False, top="results"):
    path = paths.out(top, stage, f"{setting}_{seed}.json")
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    _labels_are(fake)
    engine = load_file("engine", "research/g1_g8_v2/engine.py")
    record = dict(setting=setting, seed=seed)
    for variant in VARIANTS:
        began = time.perf_counter()
        s = _replay(setting, seed, variant)
        net = recipe.load_net(recipe.PLAN[setting][0])
        counts = measure.counts(net.y[s.rows], s.alarm)
        recall, false_alarms = phase2.rates(*counts)
        record[variant] = dict(zip(("tp", "fp", "tn", "fn"), counts), macro_f1=float(engine.macro_f1(*counts)),
                               recall=recall, false_alarms=false_alarms, thresholds=s.thresholds,
                               seconds=round(time.perf_counter() - began, 1))
        np.savez_compressed(paths.out("data", "alarms", f"{stage}_{setting}_{variant}_T_{seed}.npz"),
                            rows=s.rows, p=s.p.astype(np.float32), alarm=s.alarm, batch=s.batch)
    with open(path, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1)
    return record


def run_jobs(jobs, stage, fake=False, top="results"):
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    began, records = time.perf_counter(), []
    with ProcessPoolExecutor(SETTINGS["workers"]) as pool:
        waiting = {pool.submit(job, *j, stage, fake, top): j for j in jobs}
        for done, future in enumerate(as_completed(waiting), 1):
            records.append(future.result())
            setting, seed = waiting[future]
            score = " ".join(f"{v} {records[-1][v]['macro_f1']:.3f}" for v in VARIANTS)
            print(f"{done:3d}/{len(jobs)} {setting:9s} seed {seed:3d} | {score} | {(time.perf_counter() - began) / 60:.0f} min",
                  flush=True)
    return sorted(records, key=lambda r: (r["setting"], r["seed"]))


def decide(records):
    """The robust variant is the final model if its macro-F1 is at most 0.01 below the recipe in all four settings."""
    got = {(r["setting"], r["seed"]): r for r in records}
    want = {(s, k) for s in recipe.CHOOSE_ON for k in SETTINGS["choose_seeds"]}
    assert len(records) == len(got) and set(got) == want, "not every run"
    scores = {v: {s: float(np.mean([got[s, k][v]["macro_f1"] for k in SETTINGS["choose_seeds"]])) for s in recipe.CHOOSE_ON}
              for v in VARIANTS}
    drop = {s: scores["plain"][s] - scores["robust"][s] for s in recipe.CHOOSE_ON}
    limit = SETTINGS["g9"]["f1_drop"]
    within = all(round(d - limit, 9) <= 0 for d in drop.values())
    return dict(recipe=NAME, variant="robust" if within else "plain", limit=limit, drop=drop, scores=scores)


def robust():
    winner = json.loads(paths.out("results", "recipe.json").read_text(encoding="utf-8"))["winner"]
    assert winner == NAME, f"phase 2 chose {winner}, this code is written for {NAME}"
    for name in ("cic", "unsw"):  # fail here, not hours in, if the real labels do not load
        recipe.load_net(name)
    recipe.load_net.cache_clear()
    runs = run_jobs([(s, k) for s in recipe.CHOOSE_ON for k in SETTINGS["choose_seeds"]], "robust")
    chosen = decide(runs)
    path = paths.out("results", "final_model.json")
    if path.is_file():
        assert json.loads(path.read_text(encoding="utf-8"))["variant"] == chosen["variant"], "the saved choice differs"
    else:
        with open(path, "x", encoding="utf-8") as f:
            json.dump(dict(chosen, runs=runs), f, indent=1)
    print("final model:", chosen["recipe"], chosen["variant"], {s: round(d, 4) for s, d in chosen["drop"].items()}, flush=True)


# ---- rehearsal ------------------------------------------------------------------------------------------------------
def _measurements(setting, seed):
    """Run the four measurements once on this setting, on made-up labels, and time them."""
    began = time.perf_counter()
    plain, tough = (_replay(setting, seed, v, keep=True) for v in VARIANTS)
    net = recipe.load_net(recipe.PLAN[setting][0])
    triples = [(tough.fitted[k], plain.fitted[k], tough.rows[tough.batch == k]) for k in range(len(tough.fitted))]
    print(f"{setting}: G4", robustness.measure_g4([(a, rows) for a, _, rows in triples], net, seed), flush=True)
    print(f"{setting}: G9", robustness.measure_g9(triples, net, seed), flush=True)
    walk = list(recipe.batches(setting, "T", seed, "selection"))
    ends = [walk[0], walk[-1]]  # the first and last batch are enough to show that G8 and G11 run
    if recipe.PLAN[setting][1]:
        print(f"{setting}: G8", robustness.measure_g8([(data, rows) for _, data, rows in ends], net, seed), flush=True)
    for _, data, rows in ends:
        fitted = robustness.fit_g11(data)
        x = recipe.tables.inputs(net, rows)
        print(f"{setting}: G11 labels {len(data.labels)}", {n: round(robustness._macro_f1(net.y[rows], f.alarm(
            f.model.probability(x))), 3) for n, f in fitted.items()}, flush=True)
    print(f"{setting}: measurements took {(time.perf_counter() - began) / 60:.1f} min", flush=True)


def trial():
    """All of phase 3 on made-up labels with one seed, then each measurement once."""
    seed = SETTINGS["seeds"][0]
    _labels_are(True)
    phase2.build_encoders()
    began = time.perf_counter()
    records = run_jobs([(s, seed) for s in recipe.CHOOSE_ON], "trial3", fake=True, top="data")
    wall = (time.perf_counter() - began) / 60
    worst = 0.0
    for r in records:
        for v in VARIANTS:
            got = r[v]
            worst = max(worst, abs((got["recall"] or 0) - (got["false_alarms"] or 0)))
            print(f"{r['setting']:9s} {v:6s} recall {got['recall']:.3f} false alarms {got['false_alarms']:.3f}"
                  f" {got['seconds']:.0f} s")
    _labels_are(True)
    s = _replay("hikari", seed, "robust", arm="W", part="report")
    net = recipe.load_net("hikari")
    recall, false_alarms = phase2.rates(*measure.counts(net.y[s.rows], s.alarm))
    worst = max(worst, abs(recall - false_alarms))
    print(f"hikari    robust arm W scored {len(s.rows)} recall {recall:.3f} false alarms {false_alarms:.3f}")
    print(f"largest |recall - false alarms|: {worst:.3f} (expected at most 0.03)")
    print(f"four settings with one seed took {wall:.1f} min; robust() runs three seeds", flush=True)
    for setting in ("cic", "cic2unsw"):
        _measurements(setting, seed)
