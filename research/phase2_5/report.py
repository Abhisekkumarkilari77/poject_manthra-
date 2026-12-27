"""Judges the marks of protocol.json from networks.csv and feature_sets.csv. No model is run."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "results/phase2_5"
KEY = ["source", "target", "seed"]


def sign_flip(d):
    m = np.abs([np.mean(d * np.array(s)) for s in itertools.product((1, -1), repeat=len(d))])
    return float((m >= abs(np.mean(d)) - 1e-12).mean())


n, f = pd.read_csv(OUT / "networks.csv"), pd.read_csv(OUT / "feature_sets.csv")
assert len(n) == 12 * 20 and len(f) == 12 * 13 and not n[["macro_f1", "recall_after_attack"]].isna().any().any()
values = ["macro_f1", "attack_recall", "fpr", "roc_auc", "ece", "fresh_macro_f1", "recall_after_attack", "source_macro_f1", "fit_seconds"]
n.groupby(["labels", "source", "arm"])[values].mean().to_csv(OUT / "summary_networks.csv")
marks = []
for labels, t in n.groupby("labels"):
    w = {v: t.pivot_table(index=KEY, columns="arm", values=v) for v in values}
    only = w["macro_f1"]["target_only"] if labels else -1
    for arm in w["macro_f1"].columns.drop("plain"):
        good = (w["attack_recall"][arm] >= .8) & (w["fpr"][arm] <= .05)
        beat = w["macro_f1"][arm] > w["macro_f1"]["plain"]
        gain = (w["macro_f1"][arm] - w["macro_f1"]["plain"])
        row = dict(labels=labels, arm=arm, runs_recall_and_alarms=int(good.sum()), runs_above_plain=int(beat.sum()),
                   runs_above_target_only=int((w["macro_f1"][arm] > only).sum()) if labels and arm != "target_only" else np.nan)
        row["phase2_runs"] = int((good & beat & ((w["macro_f1"][arm] > only) if labels else True)).sum())
        for s in ("cic", "unsw"):
            g = gain.loc[s].to_numpy()
            row |= {f"gain_from_{s}": g.mean(), f"p_from_{s}": sign_flip(g),
                    f"fresh_gain_from_{s}": (w["fresh_macro_f1"][arm] - w["fresh_macro_f1"]["plain"]).loc[s].mean(),
                    f"source_loss_from_{s}": (w["source_macro_f1"]["plain"] - w["source_macro_f1"][arm]).loc[s].mean(),
                    f"robust_gain_from_{s}": (w["recall_after_attack"][arm] - w["recall_after_attack"]["plain"]).loc[s].mean()}
        row["phase5_mark"] = all(row[f"gain_from_{s}"] >= .01 and row[f"source_loss_from_{s}"] <= .01 and row[f"robust_gain_from_{s}"] >= 0 for s in ("cic", "unsw"))
        marks.append(row)
m = pd.DataFrame(marks)
m.to_csv(OUT / "marks_networks.csv", index=False)
g = f[f.selector != "all"].assign(better=lambda v: v.ci_low > 0, worse=lambda v: v.ci_high < 0)
s = g.groupby("selector").agg(better=("better", "sum"), worse=("worse", "sum"), gain=("gain", "mean"), same_direction=("same_direction_share", "mean"), highest_recall=("attack_recall", "max"))
s = s.join(f.pivot_table(index="selector", columns="source", values=["macro_f1", "roc_auc", "gain"]).pipe(lambda v: v.set_axis([f"{a}_from_{b}" for a, b in v.columns], axis=1)))
s.to_csv(OUT / "marks_features.csv")
if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(n.groupby(["labels", "source", "arm"])[values].mean().round(3).to_string())
    print(n[n.arm == "plain"].groupby(["labels", "source"])[["attack_recall", "fpr"]].agg(["min", "max"]).round(3).to_string())
    print(m.round(3).T.to_string())
    print(s.round(3).to_string())
    a = f[f.selector == "all"]
    print(a.groupby("source")[["macro_f1", "roc_auc", "attack_recall", "fpr"]].mean().round(3))
