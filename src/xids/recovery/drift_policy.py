"""Retraining policies for a stream of windows (G10). Decisions use only labels that are already available.

Model m is trained on the reference flows and the labelled flows of windows 0..m-1, so model 0 is the static one. Window t is
scored by the deployed model. Then its labelled flows arrive, and the policy may replace the model from window t+1 on.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta


def macro_f1(c) -> float:
    """c = (true positives, false positives, false negatives, true negatives)."""
    tp, fp, fn, tn = np.asarray(c, float)
    return float((2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fp + fn, 1)) / 2)


def simulate(scored, labelled, existing, ks, reference_error, use, effect=0.0, bucket=False, deploy="refreshed", schedule=None):
    """scored and labelled: counts [model, window, 4], filled for model <= window. Returns alarms and the model used per window."""
    n = scored.shape[1]
    model, since, alarms, used = 0, 0, [], []
    for t in range(n):
        used.append(model)
        if t == n - 1:
            break
        window = range(since, t + 1)
        mine = sum(labelled[model, u] for u in window)
        if schedule is not None:
            alarm = bool(schedule[t])
        else:
            signs = []
            if "existing" in use:
                signs.append(bool(existing[t]))
            if "ks" in use:
                signs.append(bool(ks[t]))
            if "error" in use:
                wrong, total = int(mine[1] + mine[2]), int(mine.sum())
                signs.append(wrong > 0 and beta.ppf(.05, wrong, total - wrong + 1) > reference_error[model])
            if "benefit" in use:
                signs.append(macro_f1(sum(labelled[u, u] for u in window)) - macro_f1(mine) > effect)
            alarm = any(signs)
            if bucket and sum(alarms) + 1 > .5 * (t + 1):
                alarm = False
        alarms.append(alarm)
        if alarm:
            model, since = (t + 1 if deploy == "refreshed" else max(t, model)), t + 1
    return np.array(alarms), np.array(used)


def outcome(scored, alarms, used, effect=0.01):
    """Pooled macro-F1, alarm share and how many useful retraining moments were caught."""
    n = scored.shape[1]
    total = sum(scored[used[t], t] for t in range(n))
    useful = np.array([macro_f1(scored[t + 1, t + 1]) - macro_f1(scored[used[t], t + 1]) >= effect for t in range(n - 1)])
    return dict(macro_f1=macro_f1(total), alarm_share=float(alarms.mean()), changes=int((np.diff(used) != 0).sum()), events=int(useful.sum()), events_caught=int((useful & alarms).sum()))
