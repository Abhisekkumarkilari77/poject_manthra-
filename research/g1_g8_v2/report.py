"""Gate tables from the saved runs, with every count recomputed from the saved predictions."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import engine
import run

OUT, IDS, CFG = run.OUT, run.IDS, run.CFG


def records(gap):
    out = {}
    for path in sorted((OUT / gap).glob("*/*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        out[r["arm"], r["run"]] = r
    return out


def recheck(gap, found):
    """Second implementation: counts from the stored alarm bits and the open labels, with plain sums."""
    from xids import final
    labels = {n: final.dev_labels(n) for n in ("cic", "unsw")}
    cohorts, bad = {}, []
    for (arm, run_id), r in found.items():
        pair, seed = run_id.split(":")
        target = pair.split(">")[1]
        key = f"{target}-{seed}"
        if key not in cohorts:
            cohorts[key] = np.load(OUT / "cohorts" / f"{key}.npz")["rows"]
        rows = cohorts[key]
        y = labels[target][rows]
        alarm = np.unpackbits(np.load(OUT / gap / arm / f"{run_id.replace('>', '-').replace(':', '-')}.npz")["alarm"],
                              count=len(rows)).astype(int)
        cell = np.bincount(2 * y + alarm, minlength=4)  # tn, fp, fn, tp
        if [int(cell[3]), int(cell[1]), int(cell[0]), int(cell[2])] != [r["tp"], r["fp"], r["tn"], r["fn"]] or set(np.unique(y)) - {0, 1}:
            bad.append((arm, run_id))
    return bad


def g1_table(found):
    rows = []
    for (arm, run_id), r in found.items():
        c = (r["tp"], r["fp"], r["tn"], r["fn"])
        base = found["A0_source_only", run_id]
        above = engine.macro_f1(*c) > engine.macro_f1(base["tp"], base["fp"], base["tn"], base["fn"])
        passed = engine.g1_passes(*c)
        clean = engine.g1_passes(*r["no_copies"])
        worst = min((b["counts"][0] / (b["counts"][0] + b["counts"][3]) for b in r["blocks"] if b["counts"][0] + b["counts"][3] >= 100),
                    default=np.nan)
        rows.append(dict(arm=arm, run=run_id, recall=r["tp"] / (r["tp"] + r["fn"]), false_alarm=r["fp"] / (r["fp"] + r["tn"]),
                         macro_f1=float(engine.macro_f1(*c)), precision=r["tp"] / max(r["tp"] + r["fp"], 1), tp=r["tp"], fp=r["fp"],
                         tn=r["tn"], fn=r["fn"], passed=bool(passed and (above or arm == "A0_source_only")), limits_only=passed,
                         passed_without_copies=clean, worst_block_recall=worst, labels_queried=r["labels_queried"],
                         labels_used=r["labels_used"], attacks_in_labels=r["attacks_in_labels"],
                         ceiling_final_model=r["ceiling_final_model"], auc_final_model=r["auc_final_model"]))
    return pd.DataFrame(rows)


def g8_table(found):
    rows = []
    for (arm, run_id), r in found.items():
        if arm in ("full", "full_rel"):
            continue
        base = found["full_rel" if arm.endswith("_rel") else "full", run_id]
        counts = lambda q: (q["tp"], q["fp"], q["tn"], q["fn"])
        gain = engine.macro_f1(*counts(r)) - engine.macro_f1(*counts(base))
        low, high = engine.gain_interval([b["counts"] for b in r["blocks"]], [b["counts"] for b in base["blocks"]],
                                         CFG["bootstrap"]["replicates"], CFG["bootstrap"]["seed"])
        rows.append(dict(arm=arm, run=run_id, macro_f1=float(engine.macro_f1(*counts(r))),
                         macro_f1_full=float(engine.macro_f1(*counts(base))), gain=float(gain), low=low, high=high,
                         passed=run.gain_passes(gain, low), recall=r["tp"] / (r["tp"] + r["fn"]),
                         false_alarm=r["fp"] / (r["fp"] + r["tn"]), columns=" ".join(map(str, r["columns"]))))
    return pd.DataFrame(rows)


def main():
    summary = {}
    for gap, make in (("g1", g1_table), ("g8", g8_table)):
        found = records(gap)
        arms = sorted({a for a, _ in found})
        missing = [(a, i) for a in arms for i in IDS if (a, i) not in found]
        if missing:
            raise SystemExit(f"{gap}: missing runs {missing[:5]}")
        bad = recheck(gap, found)
        if bad:
            raise SystemExit(f"{gap}: recomputed counts differ for {bad[:5]}")
        t = make(found)
        t.to_csv(OUT / f"{gap}_by_run.csv", index=False)
        summary[gap] = {arm: run.gate(IDS, dict(zip(g.run, g.passed))) for arm, g in t.groupby("arm")}
        print(f"\n{gap}: {len(found)} runs, counts recomputed and equal")
        if gap == "g1":
            print(t.groupby("arm").agg(runs_met=("passed", "sum"), without_copies=("passed_without_copies", "sum"),
                                       min_recall=("recall", "min"), mean_recall=("recall", "mean"),
                                       max_false_alarm=("false_alarm", "max"), ceiling_min=("ceiling_final_model", "min")).round(3).to_string())
            t["to"] = t.run.str.split(":").str[0]
            print(t.groupby(["arm", "to"])[["recall", "false_alarm", "ceiling_final_model", "attacks_in_labels", "labels_used"]].mean().round(3).to_string())
        else:
            print(t.groupby("arm").agg(runs_met=("passed", "sum"), mean_gain=("gain", "mean"), min_gain=("gain", "min"),
                                       max_gain=("gain", "max")).round(4).to_string())
            full = [found["full", i] for i in IDS], [found["full_rel", i] for i in IDS]
            diff = [float(engine.macro_f1(b["tp"], b["fp"], b["tn"], b["fn"]) - engine.macro_f1(a["tp"], a["fp"], a["tn"], a["fn"]))
                    for a, b in zip(*full)]
            print("relative minus original, all 13 features: mean", round(float(np.mean(diff)), 4), "range", round(min(diff), 4), round(max(diff), 4))
    (OUT / "gates.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary))
