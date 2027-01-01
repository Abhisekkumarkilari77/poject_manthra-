"""Command line and locks. usage: run.py trial N | lock N | choose | robust | report | test | judge

This file does not change after lock 1: the work of phase 2 and later is in phase2.py to phase5.py, loaded when asked.
"""
import hashlib
import importlib
import json
import sys
import time

import numpy as np

import paths
from paths import HERE, ROOT, SETTINGS

RESULTS = HERE / "results"
COMMANDS = dict(choose=2, robust=3, report=4, test=5, judge=5)
INPUTS = [f"context_g1_g8/data/{n}.npz" for n in ("cic", "unsw", "nidd", "iot23", "toniot", "iot23_y")] + [
    f"results/g1g8_v2/c2/data/{n}.npz" for n in ("nidd", "toniot", "hikari")] + [
    f"results/xids/data/{n}{k}" for n in ("cic", "unsw") for k in (".parquet", "_family.parquet", "_y.npy")]
BORROWED = [f"src/xids/{n}.py" for n in ("data", "features", "final", "risk", "drift", "models", "explain")] + [
    "research/g1_g8_v2/engine.py", "context_g1_g8/code/reach.py", "label_choice_g1/code/choose.py", "configs/xids_final.yaml",
    "configs/xids.yaml"]


def locked_files():
    ours = [HERE / "settings.json", HERE / "PLAN.md", *sorted(HERE.glob("code/*.py")), *sorted(HERE.glob("checks/*.py"))]
    return ours + [ROOT / k for k in INPUTS + BORROWED]


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            h.update(part)
    return h.hexdigest()


def _key(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def check(n):
    """Stop unless locks 1 to n exist and no file in any of them has changed."""
    for k in range(1, n + 1):
        path = RESULTS / f"lock_{k}.json"
        if not path.is_file():
            raise SystemExit(f"run.py lock {k} first")
        for key, digest in json.loads(path.read_text(encoding="utf-8"))["files"].items():
            file = ROOT / key
            if not file.is_file() or _sha(file) != digest:
                raise SystemExit(f"{key} was changed after lock {k}")


def lock(n):
    check(n - 1)
    files = {_key(p): _sha(p) for p in locked_files()}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"lock_{n}.json", "x", encoding="utf-8") as f:
        json.dump(dict(phase=n, at=time.strftime("%Y-%m-%d %H:%M"), files=files), f, indent=1)
    print(f"lock {n}: {len(files)} files")


def hours(units, seconds, workers):
    return sum(units[k] * seconds[k] for k in units) / workers / 3600


# ---- trial 1: flows per part and a rough run time ------------------------------------------------------------------------
def _seconds():
    """One forest (fit on 4,000 flows, score 60,000), one network (30 epochs on 4,000 flows), one pretraining epoch on 20,000."""
    import torch
    from sklearn.ensemble import RandomForestClassifier
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    x = rng.random((60000, 25)).astype(np.float32)
    y = (x[:4000, 0] + x[:4000, 1] + rng.random(4000) > 1.5).astype(int)
    t = time.perf_counter()
    RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=0).fit(x[:4000], y).predict_proba(x)
    forest = time.perf_counter() - t

    def train(inputs, target, outputs, epochs, batch, loss):
        net = torch.nn.Sequential(torch.nn.Linear(25, 128), torch.nn.SiLU(), torch.nn.Linear(128, 128), torch.nn.SiLU(),
                                  torch.nn.Linear(128, outputs))
        opt, began = torch.optim.AdamW(net.parameters(), lr=0.002), time.perf_counter()
        for _ in range(epochs):
            for i in torch.randperm(len(inputs)).split(batch):
                opt.zero_grad()
                loss(net(inputs[i]), target[i]).backward()
                opt.step()
        return time.perf_counter() - began

    a = torch.from_numpy(x[:4000])
    net = train(a, torch.from_numpy(y.astype(np.float32))[:, None], 1, 30, 256, torch.nn.functional.binary_cross_entropy_with_logits)
    b = torch.from_numpy(x[:20000])
    pretrain = train(b, b, 25, 1, 1024, torch.nn.functional.mse_loss)
    return dict(forest=forest, net=net, pretrain=pretrain)


def fit_units():
    """Fits per phase, in the units of _seconds. Arm T: 16 batches of 4 fits each; W: 6 fits; Z: 1.

    The recipe with self-training is taken to be the final one: 3 trainings per fit on up to 4 times the rows (12 units).
    """
    steps_t, per_t, self_trained = 16, 4, 12
    choose = 12 * steps_t * per_t                                                  # runs x batches x fits, one recipe
    phase2 = dict(forest=choose * 3, net=choose * (2 + self_trained) + choose * 2 * self_trained, pretrain=12 * 10 * 10)
    phase3 = dict(forest=0, net=choose * self_trained * (1 + 3), pretrain=0)        # the recipe and its robust variant
    fits = steps_t * per_t + 6 + 1 + steps_t * 5 + 5                               # three arms, plus five folds per batch
    phase4 = dict(forest=24 * (fits + steps_t * per_t * 2), net=24 * (fits * self_trained + 3 * steps_t * per_t), pretrain=0)
    phase5 = dict(forest=phase4["forest"], net=phase4["net"], pretrain=24 * 2)
    return {2: phase2, 3: phase3, 4: phase4, 5: phase5}


def trial_1():
    import split
    import tables
    for name in tables.NETWORKS:
        net = tables.load(name, fake=True)
        part = split.parts(net, SETTINGS["seeds"][0])
        line = f"{name:7s}" + "".join(f" {k} {len(v):8d}" for k, v in part.items())
        if net.minute is not None:
            steps = split.labels_time(net, part, SETTINGS["seeds"][0])
            line += " | not testable in time" if steps is None else f" | {len(steps)} batches, last has {len(steps[-1].labelled)} labels"
        print(line, flush=True)
    seconds = _seconds()
    print("seconds per unit:", {k: round(v, 2) for k, v in seconds.items()})
    total = 0.0
    for phase, units in fit_units().items():
        h = hours(units, seconds, SETTINGS["workers"])
        total += h
        print(f"phase {phase}: about {h:.1f} hours with {SETTINGS['workers']} workers")
    print(f"phases 2 to 5: about {total:.0f} hours (rough; phase 2 gives a better figure)")


def main(argv):
    usage = "usage: run.py trial N | lock N | " + " | ".join(COMMANDS)
    if len(argv) == 2 and argv[0] == "lock" and argv[1].isdigit():
        return lock(int(argv[1]))
    if len(argv) == 2 and argv[0] == "trial" and argv[1].isdigit():
        n = int(argv[1])
        return trial_1() if n == 1 else importlib.import_module(f"phase{n}").trial()
    if len(argv) == 1 and argv[0] in COMMANDS:
        n = COMMANDS[argv[0]]
        check(n)
        return getattr(importlib.import_module(f"phase{n}"), argv[0])()
    raise SystemExit(usage)


if __name__ == "__main__":
    main(sys.argv[1:])
