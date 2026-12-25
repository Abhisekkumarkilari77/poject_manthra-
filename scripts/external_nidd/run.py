"""One-time external test of G1, G2 and G8 on 5G-NIDD.

    python scripts/external_nidd/run.py rehearse <folder>   # same code on CIC development flows; no 5G label is read
    python scripts/external_nidd/run.py lock                # hash protocol, code, features and source models
    python scripts/external_nidd/run.py run                 # once: 500-label samples, predictions, then test labels
"""
from __future__ import annotations

import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from run_xids_completion import load, risk_model  # noqa: E402
from run_xids_final import CFG, Detector, Subset, baseline, data, dev_labels, features, np, pd, split, torch  # noqa: E402

from src.xids.external import nidd, score  # noqa: E402
from src.xids.features import NAMES  # noqa: E402
from src.xids.recovery import calibration as cal  # noqa: E402
from src.xids.recovery import risk_fusion as fusion  # noqa: E402
from src.xids.recovery.adaptation import FewLabel  # noqa: E402
from src.xids.recovery.partitions import draw, mask  # noqa: E402
from src.xids.risk import aurc  # noqa: E402

SEEDS, SOURCES, DETECTORS = [11, 22, 42, 101, 202, 303], ["cic", "unsw"], ("lightgbm", "net_full")
FOUR = [NAMES.index(n) for n in ("log_duration", "log_packet_rate", "log_byte_rate", "no_reply")]
RESAMPLES = 1000
CONFIG = ROOT / "configs/external_nidd"
PROTOCOL, LOCK = CONFIG / "protocol.json", CONFIG / "lock.json"
FEATURE_FILE = ROOT / "results/final_gap_campaign/nidd_flows_20261225/features.parquet"
ARCHIVE = ROOT / "Data_sets/5G-NIDD/BTS1_BTS2_fields_preserved.zip"
OUT = ROOT / "results/final_gap_campaign/nidd_score_20261225"


def predict(job):
    """Fit and predict one (source, seed). Sees features, and the labels of the 500 sampled pool flows only."""
    folder, source, seed = job
    torch.set_num_threads(1)
    z = np.load(Path(folder) / f"input_{seed}.npz")
    xl, yl, x = features(z["labelled"]), z["labels"], features(z["test"])
    b, s, ys = load(source, seed), split(source, seed), dev_labels(source)
    (p, yp), (pv, yv) = s["train"], s["validation"]
    out = {}
    # G1
    for n in DETECTORS:
        cut = cal.threshold(b[n].margin(xl)[yl == 0], "quantile", .04)
        out[f"zero_{n}"] = b[n].margin(x) >= cut
    pick = np.random.default_rng([seed, 0, 8]).choice(len(yp), 5000, replace=False)
    m = FewLabel("pooled", seed).fit(xl, yl, features(p[pick]), yp[pick])
    out["g1"] = m.score(x) >= cal.threshold(m.oof[yl == 0], "quantile", .04)
    # G2
    d, risk = b["net_full"], risk_model(b, "net_full", s, seed)
    fit = draw(source, "adapt", seed, 60000, 105, np.r_[s["rows"]["train"], s["rows"]["validation"], s["rows"]["dev"]])
    xf = features(data.flows(source)[fit])
    sf, sl, st = risk.signals(xf), risk.signals(xl), risk.signals(x)
    wf, wl = (d.predict(xf) != ys[fit]).astype(int), (d.predict(xl) != yl).astype(int)
    nothing = np.zeros(len(yl))  # the expert signal is not used by the gbm candidate
    fused = fusion.fit_scores(fusion.design(sf, d.margin(xf)), wf, fusion.design(sl, d.margin(xl)), wl, nothing, seed)["gbm"]
    by_source = int(np.argmin([aurc(v, wf) for v in sf.T]))
    by_label = fusion.best_single(sl, wl, by_source)
    out |= dict(net_pred=d.predict(x) == 1, fused=fused(fusion.design(st, d.margin(x)), np.zeros(len(x))), single=st[:, by_source], single500=st[:, by_label])
    # G8
    xs, xv, ratio = features(p), features(pv), float((yp == 0).sum() / yp.sum())
    for name, cols in (("all", list(range(len(NAMES)))), ("four", FOUR)):
        model = baseline("lightgbm", CFG["baselines"]["lightgbm"], seed, ratio).fit(xs[:, cols], yp)
        out[f"g8_{name}"] = Detector(name, Subset(model, cols)).calibrate(xv, yv, seed).predict(x) == 1
    np.savez_compressed(Path(folder) / f"{source}_{seed}.npz", single_signal=np.array([by_source, by_label]), **out)
    print("predicted", source, seed, flush=True)


def counts(y, h):
    return np.column_stack([(y == 1) & h, (y == 0) & h, (y == 1) & ~h, (y == 0) & ~h]).astype(float)


def rates(c):
    tp, fp, fn, tn = c
    f1 = (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fp + fn, 1)) / 2
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), macro_f1=f1, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


def experiment(table, labels, folder, seeds, sources, resamples, workers=3):
    """table: primitives and group. labels(rows) -> (y, attack type). Everything is written to folder, which must be new."""
    folder.mkdir(parents=True, exist_ok=False)
    pool, strict, audit = score.split(table)
    test = np.setdiff1d(np.arange(len(table)), pool)  # every group outside the pool; `strict` also lacks near copies
    p = table[data.PRIMITIVES].to_numpy(float)
    sampled = {}
    for seed in seeds:
        rows = score.sample(pool, seed)
        y, _ = labels(rows)
        sampled[seed] = dict(attacks=int(y.sum()), normal=int((y == 0).sum()), valid=bool(min(y.sum(), (y == 0).sum()) >= score.FEWEST))
        np.savez_compressed(folder / f"input_{seed}.npz", labelled=p[rows], labels=y, rows=rows, test=p[test])
    (folder / "SPLIT_AUDIT.json").write_text(json.dumps(audit | dict(test_with_near_copies=len(test), samples=sampled), indent=1))
    jobs = [(str(folder), s, seed) for s in sources for seed in seeds if sampled[seed]["valid"]]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(predict, jobs))
    files = sorted(folder.glob("*_*.npz"))
    (folder / "PREDICTION_MANIFEST.json").write_text(json.dumps({f.name: score.digest(f) for f in files}, indent=1))

    y, kind = labels(test)  # first and only use of the final test labels, after every prediction is saved
    group = table.group.to_numpy(np.uint64)[test]
    masks = dict(near_copies_removed=np.isin(test, strict), near_copies_kept=np.ones(len(test), bool))
    tables = dict(METRICS=[], PAIRED_COMPARISONS=[], ATTACK_TYPE_RESULTS=[], G1_RUNS=[], G8_RUNS=[])
    per_set = {name: evaluate(folder, name, mask, y[mask], kind[mask], group[mask], sampled, seeds, sources, resamples, tables) for name, mask in masks.items()}
    result = {gap: dict(status=score.both([r[gap]["status"] for r in per_set.values()])) for gap in ("G1", "G2", "G8")} | dict(test_sets=per_set)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{name}.csv", index=False)
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=lambda v: v.item()))
    print(json.dumps(result, indent=1, default=lambda v: v.item()))


def evaluate(folder, test_set, mask, y, kind, group, sampled, seeds, sources, resamples, tables):
    """Pass marks on one test set."""
    index = np.unique(group, return_inverse=True)[1]
    size, rng = index.max() + 1, np.random.default_rng(score.SALT)
    drawn = [np.bincount(rng.integers(0, size, size), minlength=size).astype(np.int16) for _ in range(resamples)]
    interval = lambda v: np.quantile(v, [.025, .975]).round(6).tolist()

    def spread(h):
        per_group = np.column_stack([np.bincount(index, weights=c, minlength=size) for c in counts(y, h).T])
        return np.array([[r["recall"], r["fpr"], r["macro_f1"]] for r in (rates(w @ per_group) for w in drawn)])

    g1, g2, g8, comparisons = [], [], [], []
    for source in sources:
        for seed in seeds:
            run = dict(test_set=test_set, source=source, seed=seed)
            if not sampled[seed]["valid"]:
                g1.append(run | dict(valid=False, recall=0, fpr=1, zero_recall=0))
                continue
            saved = np.load(folder / f"{source}_{seed}.npz")
            z = {k: saved[k][mask] if k != "single_signal" else saved[k] for k in saved.files}
            m = {}
            for key in ("zero_lightgbm", "zero_net_full", "g1", "net_pred", "g8_all", "g8_four"):
                draws = spread(z[key])
                m[key] = rates(counts(y, z[key]).sum(0))
                tables["METRICS"].append(run | dict(model=key) | m[key] | {f"{n}_interval": interval(draws[:, i]) for i, n in enumerate(("recall", "fpr", "macro_f1"))})
            zero = max(("zero_lightgbm", "zero_net_full"), key=lambda k: m[k]["recall"])
            g1.append(run | dict(valid=True, recall=m["g1"]["recall"], fpr=m["g1"]["fpr"], zero_recall=m[zero]["recall"]))
            g8.append(run | dict(recall=m["g8_four"]["recall"], fpr=m["g8_four"]["fpr"], macro_f1=m["g8_four"]["macro_f1"], control_macro_f1=m["g8_all"]["macro_f1"]))
            wrong = (z["net_pred"] != y).astype(int)
            a = {k: aurc(z[k], wrong) for k in ("fused", "single", "single500")}
            g2.append((z["fused"], z["single"], wrong))
            comparisons.append(run | a | dict(source_signal=int(z["single_signal"][0]), label_signal=int(z["single_signal"][1]), errors=int(wrong.sum())))
            for t in np.unique(kind):
                pick = kind == t
                tables["ATTACK_TYPE_RESULTS"].append(run | dict(attack_type=t, flows=int(pick.sum()), alarm_rate_g1=float(z["g1"][pick].mean()), alarm_rate_zero=float(z[zero][pick].mean())))
    tables["G1_RUNS"] += g1
    tables["G8_RUNS"] += g8
    tables["PAIRED_COMPARISONS"] += comparisons
    wins = sum(int(r["fused"] < r["single"]) for r in comparisons)
    low, high = score.aurc_interval(g2, group, resamples) if g2 else (np.nan, np.nan)
    valid = all(v["valid"] for v in sampled.values())
    return dict(test_flows=len(y), test_attacks=int(y.sum()), test_normal=int((y == 0).sum()),
                G1=dict(status=score.gate_g1(g1), runs_passed=sum(int(r["valid"] and score.passes_limits(r) and r["recall"] > r["zero_recall"]) for r in g1), runs=len(g1)),
                G2=dict(status=score.gate_g2(wins, len(g2), high) if valid else "INVALID", wins=wins, runs=len(g2),
                        mean_difference=float(np.mean([r["fused"] - r["single"] for r in comparisons])) if comparisons else None, interval=[float(low), float(high)]),
                G8=dict(status=score.gate_g8(g8) if valid else "INVALID", runs_passed=sum(int(score.passes_limits(r) and r["macro_f1"] > r["control_macro_f1"]) for r in g8), runs=len(g8)))


def nidd_labels():
    with zipfile.ZipFile(ARCHIVE) as z:
        raw = pd.read_csv(z.open(nidd.MEMBER), usecols=["Label", "Attack Type"], low_memory=False)
    return raw


def locked_files():
    code = [ROOT / p for p in ("scripts/external_nidd/run.py", "src/xids/external/score.py", "src/xids/external/nidd.py", "src/xids/features.py", "src/xids/models.py", "src/xids/risk.py",
                               "src/xids/recovery/adaptation.py", "src/xids/recovery/calibration.py", "src/xids/recovery/risk_fusion.py", "src/xids/recovery/partitions.py",
                               "scripts/run_xids_final.py", "scripts/run_xids_completion.py", "src/xids/data.py", "configs/xids.yaml", "configs/xids_final.yaml", "configs/xids_recovery_v1.yaml")]
    models = [data.OUT / "final" / f"models_{s}_{seed}.joblib" for s in SOURCES for seed in SEEDS]
    pools = [data.POOL / f"{s}{t}" for s in SOURCES for t in (".parquet", "_y.npy")]
    return [PROTOCOL, FEATURE_FILE, ARCHIVE, *code, *models, *pools]


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "rehearse":
        ok = np.flatnonzero(mask("cic", "inner"))
        rows = np.sort(np.random.default_rng(5).choice(ok, 60000, replace=False))
        t = pd.read_parquet(data.POOL / "cic.parquet", columns=data.PRIMITIVES + ["group"]).iloc[rows].reset_index(drop=True)
        yd = dev_labels("cic")[rows]
        experiment(t, lambda r: (yd[r], np.where(yd[r] == 1, "attack", "Benign")), Path(sys.argv[2]), [11], SOURCES, 50, 2)
    elif step == "lock":
        score.write_lock(LOCK, locked_files())
        print("locked", len(score.check_lock(LOCK)), "files")
    elif step == "run":
        score.check_lock(LOCK)
        table = pd.read_parquet(FEATURE_FILE)
        raw, records = nidd_labels(), table.first_record.to_numpy()
        experiment(table, lambda r: score.decode(raw, records[r]), OUT, SEEDS, SOURCES, RESAMPLES)
    else:
        raise SystemExit(__doc__)
