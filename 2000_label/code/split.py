"""Which flows may be used for what, and when their labels arrive.

Times are those of the END of a flow (`minute`). A flow of minute m is finished at (m + 1) * 60, on CIC 60 s later still,
because its start times were cut to the minute.
"""
import csv
from dataclasses import dataclass

import numpy as np
import pandas as pd

from paths import SETTINGS, load as load_file


@dataclass
class Step:
    batch: int
    start: float             # when the batch begins; None times in the whole-period arm
    labelled: np.ndarray     # flows whose labels have arrived
    asked: np.ndarray
    arrived: np.ndarray
    selection: np.ndarray    # scored in this batch
    report: np.ndarray


def parts(net, seed):
    """Row positions of warm-up, label lane, selection and report. No flow group is in two of the last three."""
    n = len(net.y)
    u = (pd.util.hash_array(net.group ^ np.uint64(seed * 7919 + 5)) % 10).astype(int)
    lane_tenths = round(10 * SETTINGS["lane_share"])
    if net.minute is None:  # hikari: a tenth of the groups stands in for the warm-up
        warm, lane, selection, report = u == 0, (u >= 1) & (u < 1 + lane_tenths), np.zeros(n, bool), u >= 1 + lane_tenths
    else:
        first = min(SETTINGS["warmup_max"], int(n * SETTINGS["warmup_share"]))
        warm, lane = np.arange(n) < first, u < lane_tenths
        chosen = round(10 * SETTINGS["selection_share"]) if net.name in ("cic", "unsw") else 0
        selection = ~warm & ~lane & (u < lane_tenths + chosen)
        report = ~warm & ~lane & ~selection
    return dict(warmup=np.flatnonzero(warm), lane=np.flatnonzero(lane), selection=np.flatnonzero(selection),
                report=np.flatnonzero(report))


def labels_whole(net, part, seed, budget=None):
    choose = load_file("choose", "label_choice_g1/code/choose.py")
    return choose.random_choice(part["lane"], budget or SETTINGS["labels"], seed)


def labels_time(net, part, seed, budget=None):
    """One Step per batch. None when there are no times, or no label could arrive before the recording ends."""
    if net.minute is None:
        return None
    engine = load_file("engine", "research/g1_g8_v2/engine.py")
    budget = budget or SETTINGS["labels"]
    delay, n, warm = SETTINGS["delay_s"], len(net.y), len(part["warmup"])
    start = net.minute.astype(np.int64) * 60.0
    ready = start + 60 + (60 if net.name == "cic" else 0)
    if start[-1] - start[warm] < delay:
        return None
    lane = np.zeros(n, bool)
    lane[part["lane"]] = True
    batches = engine.blocks(start, warm, int(np.ceil((n - warm) / SETTINGS["batches"])))
    broker = engine.Broker(net.y, lane, ready, budget, delay)
    rng, asked_at = np.random.default_rng([seed, 31]), []

    def ask(count, now):
        pool = part["lane"][ready[part["lane"]] <= now]
        pool = pool[~np.isin(pool, broker.queried)]
        count = min(count, len(pool), budget - len(broker.queried))
        broker.request(rng.choice(pool, count, replace=False), now)
        asked_at.extend([now] * count)

    ask(round(SETTINGS["first_batch"] * budget / SETTINGS["labels"]), start[batches[0][0]] - delay)
    steps = []
    for k, (lo, hi) in enumerate(batches):
        labelled, _ = broker.released(start[lo])
        asked = np.array(asked_at[:len(labelled)])
        scored = {p: part[p][(part[p] >= lo) & (part[p] < hi)] for p in ("selection", "report")}
        steps.append(Step(k, float(start[lo]), labelled, asked, asked + delay, **scored))
        later = len(batches) - 1 - k  # batches that can still use a new label: what is left of the budget is spread over them
        if later:
            ask(-(-(budget - len(broker.queried)) // later), start[lo])
    return steps


def save_labels(path, net, step):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "asked_at", "arrived_at", "label", "family"])
        for i, asked, arrived in zip(step.labelled, step.asked, step.arrived):
            w.writerow([net.row[i], asked, arrived, net.y[i], net.family[i]])
