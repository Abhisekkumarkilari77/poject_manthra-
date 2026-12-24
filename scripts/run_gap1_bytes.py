"""Gap 1 zero-shot retry: the earlier CSV pipeline plus byte features in one confirmed unit.

    python scripts/run_gap1_bytes.py --fit cic --seed 11   # 9 jobs: cic, unsw_src, ton x 3 seeds
    python scripts/run_gap1_bytes.py --lock
    python scripts/run_gap1_bytes.py --score
    python scripts/run_gap1_bytes.py --explain             # diagnostic with labels, after scoring only
Target labels stay sealed until every prediction is saved and hashed. Needs the byte cohorts from
`scripts/run_phase1_gap2.py --cohort`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_proposed_gap1 import metrics, raw_scores, train  # noqa: E402  (sets one thread per process)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from src.features.scale_free_features import ratios  # noqa: E402
from src.hybrid.data import PAIRS, SPEC, checked, load  # noqa: E402
from src.utils.label_vault import SealedLabels, assert_disjoint, write_lock  # noqa: E402

CONFIG = ROOT / "configs/gap1_bytes.yaml"
OUT = ROOT / "results/gap1_bytes"
COHORTS = ROOT / "results/phase1_open_gaps/gap2/cohorts"
PRIMITIVES = ["flow_duration_s", "fwd_packets", "bwd_packets"]
SOURCES = ("cic", "unsw_src", "ton")


def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def byte_features(packets, ip_bytes, floor: float) -> np.ndarray:
    """Four size features. A side without packets counts 0 bytes; unknown bytes stay missing."""
    packets, ip_bytes = np.asarray(packets, dtype=float), np.asarray(ip_bytes, dtype=float)
    total = np.where(packets > 0, np.maximum(ip_bytes, floor * packets), 0.0)  # NaN passes through
    size = np.divide(total, packets, out=np.zeros_like(total), where=packets > 0)
    both = total.sum(axis=1)
    share = np.divide(total[:, 0], both, out=np.full(len(both), 0.5), where=both != 0)
    return np.column_stack([np.log1p(size), np.log1p(both), share])


def dataset(role):
    """Features of one cohort. Reads no labels."""
    cohort = load(role)
    raw, protocol = cohort.raw, np.minimum(cohort.raw[:, 3].astype(int), 3)
    base = np.column_stack([np.log1p(raw[:, :3]), ratios(raw[:, 1:3])[:, [0, 3, 4]], raw[:, 2] == 0,
                            raw[:, 1] == 0, protocol[:, None] == np.arange(4)])  # as in csv_data()
    frame = pd.read_parquet(COHORTS / f"{role}.parquet").iloc[cohort.rows]
    if not np.isclose(frame[PRIMITIVES].to_numpy(float), raw[:, :3], rtol=1e-6, atol=1e-9).all():
        raise ValueError(f"Byte rows do not match the {role} cohort")
    extra = byte_features(raw[:, 1:3], frame[["fwd_ip_bytes", "bwd_ip_bytes"]],
                          config()["features"]["minimum_packet_size"])
    groups = (pd.util.hash_pandas_object(pd.DataFrame(raw[:, :3]), index=False)).to_numpy()
    return dict(x=np.column_stack([base, extra]).astype(np.float32), p=protocol, groups=groups,
                duration=raw[:, 0], rows=cohort.rows, row_id=frame.row_id.to_numpy())


def labels(role) -> SealedLabels:
    return SealedLabels(ROOT / SPEC[role]["labels"][0], name=role)


def fit(source, seed):
    OUT.mkdir(parents=True, exist_ok=True)
    data = dataset(source)
    y = np.load(checked(source, "labels"))[data["rows"]].astype(int)
    winners, history, parts = train((data["x"], data["p"], y, data["groups"], data["duration"]), seed)
    control = np.load(ROOT / config()["control"] / f"{source}_{seed}.npz")
    for part, name in zip(parts, ("train", "cal", "val", "fval")):
        if not np.array_equal(part, control[name]):
            raise ValueError(f"Split '{name}' differs from the control run")
    tag = f"{source}_{seed}"
    joblib.dump(winners, OUT / f"{tag}.joblib", compress=2)
    pd.DataFrame(history).assign(source=source, seed=seed).to_csv(OUT / f"{tag}_selection.csv", index=False)
    for exp, (origin, target) in PAIRS.items():
        if origin != source:
            continue
        other = dataset(target)
        sizes = assert_disjoint({**{k: data["row_id"][i] for k, i in zip(("train", "cal", "val", "fval"), parts)},
                                 "target": other["row_id"]})
        scores, thresholds, chosen = [], [], []
        for cap in config()["source_fpr_caps"]:
            _, model, calibrator, row = winners[cap]
            scores.append(calibrator.predict_proba(raw_scores(model, other["x"], other["p"])[:, None])[:, 1])
            thresholds.append(row["threshold"])
            chosen.append(row["model"])
        np.savez_compressed(OUT / f"{exp}_{seed}.npz", scores=np.array(scores), thresholds=thresholds,
                            models=np.array(chosen), rows=other["rows"])
        print("saved", exp, seed, chosen, sizes, flush=True)


def runs():
    return [(e, s) for e in PAIRS for s in config()["seeds"]]


def lock():
    outputs = [OUT / f"{e}_{s}.npz" for e, s in runs()]
    outputs += [OUT / f"{r}_{s}{x}" for r in SOURCES for s in config()["seeds"] for x in (".joblib", "_selection.csv")]
    write_lock(OUT / "lock.json", [labels(r) for r in sorted({t for _, t in PAIRS.values()})], outputs + [CONFIG])
    print("locked", len(outputs) + 1, "files")


def best_possible(y, score, gate):
    """Diagnostic that uses target labels: could ANY threshold pass with this ranking?"""
    fpr, recall, _ = roc_curve(y, score, drop_intermediate=False)
    allowed = fpr <= gate["fpr"]
    passes = allowed & (recall >= gate["attack_recall"]) & ((1 + recall - fpr) / 2 >= gate["balanced_accuracy"])
    return float(recall[allowed].max()), bool(passes.any())


def score():
    cfg, rows = config(), []
    for exp, seed in runs():
        with np.load(OUT / f"{exp}_{seed}.npz") as z:
            saved = {k: z[k] for k in z.files}
        y = labels(PAIRS[exp][1]).open(OUT / "lock.json")[saved["rows"]].astype(int)
        for i, cap in enumerate(cfg["source_fpr_caps"]):
            reachable, any_threshold = best_possible(y, saved["scores"][i], cfg["gate"])
            rows.append(dict(experiment=exp, seed=seed, source_fpr_cap=cap, model=str(saved["models"][i]),
                             **metrics(y, saved["scores"][i], saved["thresholds"][i]),
                             best_recall_at_fpr20=reachable, any_threshold_passes=any_threshold))
    table = pd.DataFrame(rows)
    keys = ["experiment", "seed", "source_fpr_cap"]
    old = pd.read_csv(ROOT / cfg["control"] / "target_metrics.csv")
    kept = ["roc_auc", "attack_recall", "fpr", "balanced_accuracy", "gate_pass"]
    table = table.merge(old[keys + kept], on=keys, suffixes=("", "_control"), validate="one_to_one")
    if len(table) != cfg["gate"]["required_passes"]:
        raise ValueError("Incomplete grid")
    table.to_csv(OUT / "results.csv", index=False)
    summary = table.groupby("experiment").agg(
        roc_auc=("roc_auc", "mean"), roc_auc_control=("roc_auc_control", "mean"), attack_recall=("attack_recall", "mean"),
        fpr=("fpr", "mean"), balanced_accuracy=("balanced_accuracy", "mean"),
        balanced_accuracy_control=("balanced_accuracy_control", "mean"), best_recall_at_fpr20=("best_recall_at_fpr20", "mean"),
        passes=("gate_pass", "sum"), checks_with_a_passing_threshold=("any_threshold_passes", "sum"))
    summary.to_csv(OUT / "summary.csv")
    passes = int(table.gate_pass.sum())
    gate = dict(gap=1, protocol="zero-shot, source only", passes=passes, required=cfg["gate"]["required_passes"],
                control_passes=int(table.gate_pass_control.sum()),
                status="filled" if passes == cfg["gate"]["required_passes"] else "not_filled",
                checks_with_a_passing_threshold=int(table.any_threshold_passes.sum()),
                labels_opened_after_lock=True, blind=False)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(table.drop(columns=["accuracy", "collapse"]).round(3).to_string(index=False))
    print(summary.round(3).to_string())
    print(json.dumps(gate, indent=1))


def explain():
    """Diagnostic after scoring: does each feature point to attacks the same way in every dataset?"""
    names = {0: "duration", 1: "fwd_packets", 2: "bwd_packets", 12: "fwd_mean_size", 13: "bwd_mean_size",
             14: "total_bytes", 15: "fwd_byte_share"}
    rows = []
    for role in SPEC:
        data = dataset(role)
        y = np.load(checked(role, "labels"))[data["rows"]].astype(int)
        for number, protocol in ((0, "tcp"), (1, "udp")):
            pick = data["p"] == number
            for column, name in names.items():
                known = pick & np.isfinite(data["x"][:, column])
                rows.append(dict(dataset=role, protocol=protocol, feature=name, flows=int(known.sum()),
                                 attack_share=float(y[known].mean()),
                                 auc=float(roc_auc_score(y[known], data["x"][known, column])) if np.ptp(y[known]) else np.nan))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "feature_direction.csv", index=False)
    print(table.pivot(index=["protocol", "feature"], columns="dataset", values="auc").round(2).to_string())
    print(table.groupby(["protocol", "dataset"])[["flows", "attack_share"]].max().round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", choices=SOURCES)
    parser.add_argument("--seed", type=int, choices=(11, 22, 42))
    for flag in ("--lock", "--score", "--explain"):
        parser.add_argument(flag, action="store_true")
    a = parser.parse_args()
    if a.fit and a.seed:
        fit(a.fit, a.seed)
    elif a.lock:
        lock()
    elif a.score:
        score()
    elif a.explain:
        explain()
    else:
        parser.error("Choose --fit SOURCE --seed N, --lock, --score or --explain")
