"""Build every table of the two-dataset study from the raw result files. No number is typed by hand."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.xids import data  # noqa: E402
from src.xids.features import FEATURES, NAMES, features  # noqa: E402

OUT = data.OUT / "summary"
KEYS = ["macro_f1", "attack_recall", "fpr", "accuracy", "precision", "balanced_accuracy", "roc_auc", "pr_auc"]
BASE = list(data.config()["baselines"])


def raw(stage):
    files = sorted(data.OUT.glob(f"{stage}_[0-9][0-9].csv"))
    assert len(files) == 3, (stage, files)
    return pd.concat(map(pd.read_csv, files), ignore_index=True)


def save(name, table):
    table.to_csv(OUT / f"{name}.csv", index=False)
    return table


def main():
    OUT.mkdir(exist_ok=True)
    seed = data.config()["seeds"][0]
    x, y = {}, {}
    for n in data.config()["datasets"]:
        rows = data.partitions(n, seed)["train"]
        x[n], y[n] = features(data.flows(n)[rows]), np.load(data.POOL / f"{n}_y.npy")[rows]
    shift = []
    for i, f in enumerate(NAMES):
        a, b = (roc_auc_score(y[n], x[n][:, i]) for n in ("cic", "unsw"))
        shift.append(dict(feature=f, meaning=FEATURES[f], ks_all=ks_2samp(x["cic"][:, i], x["unsw"][:, i]).statistic,
                          ks_normal=ks_2samp(x["cic"][y["cic"] == 0, i], x["unsw"][y["unsw"] == 0, i]).statistic,
                          ks_attack=ks_2samp(x["cic"][y["cic"] == 1, i], x["unsw"][y["unsw"] == 1, i]).statistic,
                          attack_auc_cic=a, attack_auc_unsw=b, direction_flips=bool((a - .5) * (b - .5) < 0)))
    shift = save("feature_shift", pd.DataFrame(shift))
    contract = dict(datasets=data.config()["datasets"], population=data.config()["population"], primitives=dict(
        duration_s="seconds", fwd_packets="count, initiator to responder", bwd_packets="count, responder to initiator",
        fwd_bytes="IP bytes (headers included)", bwd_bytes="IP bytes (headers included)", is_udp="protocol"), features=FEATURES,
        adapters=dict(cic="payload bytes + transport headers + 20 bytes IP header per packet; microseconds to seconds; 12-hour clock repaired",
                      unsw="published sbytes/dbytes already count IP bytes; proto text mapped to TCP/UDP"),
        byte_check="In the earlier capture check, conversions were exact for UDP and within 0 to 6 bytes per packet for TCP",
        excluded=dict(other_protocols="byte units not confirmed", ports_and_addresses="identify the lab, not the behaviour",
                      ttl_and_tcp_flags="not measured the same way in both exports"))
    (data.ROOT / "COMMON_FEATURE_CONTRACT.json").write_text(json.dumps(contract, indent=1), encoding="utf-8")

    e = raw("evaluation")
    t = e.groupby(["experiment", "protocol", "model"])[KEYS + ["microseconds_per_flow", "model_kb"]].agg(["mean", "std"])
    t.columns = [a if b == "mean" else a + "_sd" for a, b in t.columns]
    save("transfer", t.reset_index())
    zero = e[e.protocol == "source_only"]
    f1 = zero.pivot_table(index=["experiment", "seed"], columns="model", values="macro_f1")
    gains = raw("gains")
    rows = []
    for r in gains.itertuples():
        v = f1.loc[r.experiment, r.seed]
        rows.append({**r._asdict(), "best_baseline_on_target": v[BASE].idxmax(), "gain_over_best_baseline": v[r.proposed] - v[BASE].max(),
                     "gain_over_logistic_regression": v[r.proposed] - v["logistic_regression"]})
    comparisons = save("comparisons", pd.DataFrame(rows).drop(columns="Index"))

    adv = raw("adversarial")
    robust = save("robustness", adv.groupby(["experiment", "strength", "attack", "queries", "model"])[
        ["detected_before", "recall_before", "recall_after", "evasion_of_detected"]].mean().reset_index())

    d = pd.concat([pd.read_csv(data.OUT / f"drift_{n}.csv") for n in x])
    s = d[d.window >= 0].groupby(["dataset", "model", "strategy", "seed"])[["tp", "fp", "fn", "tn"]].sum().reset_index()
    s["macro_f1"] = (2 * s.tp / (2 * s.tp + s.fp + s.fn) + 2 * s.tn / (2 * s.tn + s.fp + s.fn)) / 2
    s["attack_recall"], s["fpr"] = s.tp / (s.tp + s.fn), s.fp / (s.fp + s.tn)
    ref = d[d.window < 0][["dataset", "model", "strategy", "seed", "macro_f1"]]
    per_seed = pd.concat([s, ref])
    strategies = save("drift_strategies", per_seed.groupby(["dataset", "model", "strategy"])[["macro_f1", "attack_recall", "fpr"]].mean().reset_index())
    d["error"] = (d.fp + d.fn) / (d.tp + d.fp + d.fn + d.tn)
    save("drift_performance", d[d.window >= 0].groupby(["dataset", "model", "strategy", "window"])[["macro_f1", "error"]].mean().reset_index())
    w = pd.concat([pd.read_csv(data.OUT / f"drift_windows_{n}.csv") for n in x])
    number = w.select_dtypes(["number", "bool"]).columns.difference(["seed", "window"])
    windows = save("drift_windows", w.groupby(["dataset", "model", "window"]).agg({"start": "first", **{c: "mean" for c in number}}).reset_index())

    ex = raw("explanation")
    explanation = save("explanation", ex.groupby(["experiment", "model", "condition"]).mean(numeric_only=True).drop(columns="seed").reset_index())
    save("importance", raw("importance").groupby(["experiment", "model", "feature"]).mean_abs_shap.mean().reset_index())

    ab = raw("ablation").groupby(["experiment", "model"])[["recall_before", "recall_after", "explanation_cosine"]].mean().reset_index()
    nets = zero[zero.model.str.startswith("net_")].groupby(["experiment", "model"])[["macro_f1", "roc_auc", "attack_recall", "fpr"]].mean().reset_index()
    save("ablation", nets.merge(ab, how="left"))

    long = [("RG02", zero.melt(["experiment", "seed", "model"], KEYS), "evaluation_<seed>.csv"),
            ("RG02-target-aware", e[e.protocol != "source_only"].melt(["experiment", "seed", "model"], KEYS), "evaluation_<seed>.csv"),
            ("RG03", adv.assign(model=adv.model + "|" + adv.strength + "|" + adv.attack + "|" + adv.queries.astype(str)).melt(
                ["experiment", "seed", "model"], ["recall_before", "recall_after", "evasion_of_detected"]), "adversarial_<seed>.csv"),
            ("RG04", per_seed.assign(experiment="drift_" + per_seed.dataset, model=per_seed.model + "|" + per_seed.strategy).melt(
                ["experiment", "seed", "model"], ["macro_f1", "attack_recall", "fpr"]), "drift_<dataset>.csv"),
            ("RG05", ex.assign(model=ex.model + "|" + ex.condition).melt(["experiment", "seed", "model"], ["cosine", "spearman", "top3_overlap",
                "additivity_error", "sampling_cosine", "random_label_cosine", "deletion_top3", "deletion_random3"]), "explanation_<seed>.csv"),
            ("RG06", raw("ablation").melt(["experiment", "seed", "model"], ["recall_before", "recall_after", "explanation_cosine"]), "ablation_<seed>.csv")]
    table = pd.concat([v.assign(objective=o, file=f) for o, v, f in long]).dropna(subset=["value"])
    table[["objective", "experiment", "seed", "model", "variable", "value", "file"]].to_csv(data.ROOT / "RESEARCH_RESULTS.csv", index=False)
    pd.set_option("display.width", 230, "display.max_rows", 300, "display.max_columns", 30)
    for name, v in dict(shift=shift.drop(columns="meaning"), comparisons=comparisons, strategies=strategies, windows=windows, explanation=explanation,
                        ablation=pd.read_csv(OUT / "ablation.csv")).items():
        print("\n##", name, "\n" + v.round(3).to_string(index=False))
    print(len(table), len(robust))


if __name__ == "__main__":
    main()
