"""Source-only comparison for the proposed four classifiers. No downstream fitting."""
import os
import sys
import argparse
from pathlib import Path
from time import perf_counter

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from src.models.protocol_experts import ProtocolExpertClassifier
from src.models.group_dro import GroupDROProtocolExperts
from src.hybrid.data import PAIRS, split, digest
from src.hybrid.models import supervised, CAPS
from src.proposed.flows import uniform_data, csv_data, capture_split


def candidates(seed):
    return {
        "HGB": supervised("HGB", seed),
        "ET": supervised("ET", seed),
        "ProtocolExperts": ProtocolExpertClassifier(random_state=seed, max_iter=55),
        "GroupDRO": GroupDROProtocolExperts(random_state=seed, rounds=3),
    }


def raw_scores(model, x, p):
    if isinstance(model, (ProtocolExpertClassifier, GroupDROProtocolExperts)):
        return model.predict_proba(x, p)[:, 1]
    return model.predict_proba(x)[:, 1]


def operating(y, prob):
    f, r, t = roc_curve(y, prob, drop_intermediate=False)
    for cap in CAPS:
        valid = np.flatnonzero(f <= cap)
        i = valid[r[valid].argmax()]
        yield dict(
            source_fpr_cap=cap,
            threshold=float(t[i]),
            source_recall=r[i],
            source_fpr=f[i],
        )


def train(dataset, seed, *, by_capture=False):
    x, p, y, groups, duration = dataset
    tr, ca, va, fv = (
        capture_split(groups, y, seed) if by_capture else split(groups, seed)
    )
    if any(np.unique(y[idx]).size != 2 for idx in (tr, ca, va)):
        raise ValueError("Source partition lacks class support")
    cuts = np.quantile(duration[tr], [0.25, 0.5, 0.75])
    subgroups = p[tr] * 4 + np.digitize(duration[tr], cuts)
    rows = []
    winners = {}
    for name, model in candidates(seed).items():
        start = perf_counter()
        if name == "GroupDRO":
            model.fit(x[tr], y[tr], p[tr], subgroups)
        elif name == "ProtocolExperts":
            model.fit(x[tr], y[tr], p[tr])
        else:
            w = len(tr) / (2 * np.bincount(y[tr])[y[tr]])
            model.fit(x[tr], y[tr], sample_weight=w)
        cal = LogisticRegression().fit(raw_scores(model, x[ca], p[ca])[:, None], y[ca])
        scores = cal.predict_proba(raw_scores(model, x[va], p[va])[:, None])[:, 1]
        auc = roc_auc_score(y[va], scores)
        seconds = perf_counter() - start
        for point in operating(y[va], scores):
            cap = point["source_fpr_cap"]
            row = dict(model=name, validation_auc=auc, seconds=seconds, **point)
            rows.append(row)
            rank = (point["source_recall"], -point["source_fpr"], auc)
            if cap not in winners or rank > winners[cap][0]:
                winners[cap] = (rank, model, cal, row)
    return winners, rows, (tr, ca, va, fv)


def metrics(y, score, t):
    h = score >= t
    recall = h[y == 1].mean()
    fpr = h[y == 0].mean()
    ba = (1 + recall - fpr) / 2
    collapse = h.all() or not h.any()
    return dict(
        accuracy=(h == y).mean(),
        balanced_accuracy=ba,
        attack_recall=recall,
        fpr=fpr,
        collapse=collapse,
        roc_auc=roc_auc_score(y, score),
        gate_pass=ba >= 0.65 and recall >= 0.65 and fpr <= 0.2 and not collapse,
    )


def run(track, root, out):
    out.mkdir(parents=True, exist_ok=True)
    data = uniform_data(root, out) if track == "uniform" else csv_data()
    history = []
    results = []
    for source in ("cic", "unsw_src", "ton"):
        src = "unsw" if track == "uniform" and source == "unsw_src" else source
        for seed in (11, 22, 42):
            print("Source selection", src, seed, flush=True)
            winners, rows, parts = train(data[src], seed, by_capture=track == "uniform")
            tag = f"{src}_{seed}"
            path = out / (tag + ".joblib")
            joblib.dump(winners, path, compress=2)
            model_hash = digest(path)
            np.savez_compressed(
                out / (tag + ".npz"),
                train=parts[0],
                cal=parts[1],
                val=parts[2],
                fval=parts[3],
            )
            history.extend(dict(source=src, seed=seed, **row) for row in rows)
            for exp, (s, target) in PAIRS.items():
                if s != source:
                    continue
                tgt = "unsw" if track == "uniform" and target == "unsw_tgt" else target
                x, p, y, _, _ = data[tgt]
                scores = {}
                for cap, (_, model, cal, row) in winners.items():
                    name = row["model"]
                    if name not in scores:
                        scores[name] = cal.predict_proba(
                            raw_scores(model, x, p)[:, None]
                        )[:, 1]
                    result = metrics(y, scores[name], row["threshold"])
                    results.append(
                        dict(
                            experiment=exp,
                            seed=seed,
                            track=track,
                            model_hash=model_hash,
                            **row,
                            **result,
                        )
                    )
                np.savez_compressed(out / f"{exp}_{seed}.npz", **scores)
            pd.DataFrame(history).to_csv(out / "source_selection.csv", index=False)
            pd.DataFrame(results).to_csv(out / "target_metrics.csv", index=False)
    frame = pd.DataFrame(results)
    if (
        len(frame) != 36
        or frame.duplicated(["experiment", "seed", "source_fpr_cap"]).any()
    ):
        raise ValueError("Incomplete grid")
    summary = frame.groupby(["experiment", "source_fpr_cap"]).agg(
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_attack_recall=("attack_recall", "mean"),
        mean_fpr=("fpr", "mean"),
        gate_passes=("gate_pass", "sum"),
    )
    summary.to_csv(out / "target_summary.csv")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["uniform", "csv"], default="uniform")
    parser.add_argument(
        "--captures", type=Path, default=ROOT / "Data_sets/Original_PCAP"
    )
    args = parser.parse_args()
    try:
        run(
            args.track,
            args.captures,
            ROOT / "results/proposed_gaps" / ("gap1_" + args.track),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
