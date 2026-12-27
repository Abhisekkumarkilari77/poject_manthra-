"""One-time test of the narrower G1 and G8 claims on HIKARI-2021 (configs/narrow_hikari/protocol.json).

    python scripts/narrow_hikari/score_hikari.py rehearse <new folder> <cache>   # same code on CIC development flows as a stand-in
    python scripts/narrow_hikari/score_hikari.py lock
    python scripts/narrow_hikari/score_hikari.py run <cache>                     # once

Order inside a run: labels of the label pool, then every prediction, then the labels of the test flows.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/gap_round3"), str(ROOT / "scripts/narrow_hikari")]

import score_toniot as earlier  # noqa: E402  (the adapted detector, the feature choice and their loaders, unchanged)
import hikari  # noqa: E402
from develop import sample  # noqa: E402
from run_xids_completion import interval  # noqa: E402
from run_xids_final import data, features, np, pd, split  # noqa: E402

from src.xids.external import score  # noqa: E402

iot_run = earlier.iot_run
SEEDS, G8_SOURCES = earlier.SEEDS, earlier.G8_SOURCES
CONFIG = ROOT / "configs/narrow_hikari"
PROTOCOL, LOCK = CONFIG / "protocol.json", CONFIG / "lock.json"
FEATURE_FILE = ROOT / "results/final_gap_campaign/hikari_flows_20261227/features.parquet"
ARCHIVE = ROOT / "Data_sets/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv.zip"
OUT = ROOT / "results/final_gap_campaign/hikari_score_20261227"


def judge(t, folder, seeds, yt, strict, resamples):
    test = t["test"]
    tables, result = {"G1_RUNS": [], "G8_RUNS": []}, {}
    for name, mask in dict(near_copies_removed=np.isin(np.arange(len(test)), strict), near_copies_kept=np.ones(len(test), bool)).items():
        y, g1, g8 = yt[mask], [], []
        for seed in seeds:
            path = folder / f"adapted_{seed}.npz"
            run = dict(test_set=name, seed=seed)
            if not path.exists():
                tables["G1_RUNS"].append(run | dict(valid=False))
                continue
            z = np.load(path)
            m = iot_run.rates(y, (z["score"] >= z["cut"])[mask])
            g1.append(m)
            tables["G1_RUNS"].append(run | dict(valid=True, meets_both_limits=bool(m["recall"] >= .8 and m["fpr"] <= .05)) | m)
        for source in G8_SOURCES:
            for seed in seeds:
                path = folder / f"g8_{source}_{seed}.npz"
                run = dict(test_set=name, source=source, seed=seed)
                if not path.exists():
                    tables["G8_RUNS"].append(run | dict(valid=False))
                    continue
                z = np.load(path)
                h, g = z["chosen"][mask], z["all"][mask]
                low, high = interval(y, h.astype(int), g.astype(int), resamples, seed)
                a, b = iot_run.rates(y, h)["macro_f1"], iot_run.rates(y, g)["macro_f1"]
                g8.append(dict(gain=a - b, better=bool(low > 0)))
                tables["G8_RUNS"].append(run | dict(valid=True, clearly_better=bool(low > 0), low=low, high=high, macro_f1=a, macro_f1_all=b,
                                                    columns=str(z["columns"].tolist())))
        recall = float(np.mean([m["recall"] for m in g1])) if g1 else float("nan")
        fpr = float(np.mean([m["fpr"] for m in g1])) if g1 else float("nan")
        gain = float(np.mean([r["gain"] for r in g8])) if g8 else float("nan")
        better = int(sum(r["better"] for r in g8))
        ok1 = len(g1) == len(seeds) and recall >= .8 and fpr <= .05
        ok8 = gain > .01 and better >= 9
        result[name] = dict(flows=int(mask.sum()), attacks=int(y.sum()),
                            G1=dict(status="CONFIRMED" if ok1 else "NOT_CONFIRMED", mean_recall=recall, mean_false_alarms=fpr, runs=len(g1)),
                            G8=dict(status="CONFIRMED" if ok8 else "NOT_CONFIRMED", mean_gain=gain, clearly_better=better, runs=len(g8)))
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(folder / f"{key}.csv", index=False)
    return {g: dict(status=score.both([r[g]["status"] for r in result.values()])) for g in ("G1", "G8")} | dict(test_sets=result)


def experiment(table, labels, folder, cache, seeds, resamples=500, workers=2):
    folder.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    pool, strict, audit = score.split(table)
    test = np.setdiff1d(np.arange(len(table)), pool)
    y = np.full(len(table), -1)
    y[pool] = labels(pool)  # pool labels only
    np.savez(cache / "target.npz", p=table[data.PRIMITIVES].to_numpy(float), y=y, pool=pool, test=test)
    for name in earlier.SOURCES[:3]:
        sample(name, cache)
    for source in G8_SOURCES:
        for seed in seeds:
            s = split(source, seed)
            (pt, ys), (pv, yv) = s["train"], s["validation"]
            np.savez(cache / f"g8_{source}_{seed}.npz", xt=features(pt), yt=ys, xv=features(pv), yv=yv)
    audit |= dict(test_with_near_copies=len(test), pool_attacks=int((y[pool] == 1).sum()), pool_normal=int((y[pool] == 0).sum()),
                  labelled_500={seed: int(y[score.sample(pool, seed)].sum()) for seed in seeds})
    (folder / "SPLIT_AUDIT.json").write_text(json.dumps(audit, indent=1, default=lambda v: v.item()))
    jobs = [("adapted", cache, folder, s) for s in seeds] + [("g8", cache, folder, n, s) for n in G8_SOURCES for s in seeds]
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(earlier.run_job, jobs))
    (folder / "PREDICTION_MANIFEST.json").write_text(json.dumps({f.name: score.digest(f) for f in sorted(folder.glob("*.npz"))}, indent=1))

    yt = labels(test)  # first and only use of the test labels, after every prediction is saved
    result = judge(iot_run.target(cache), folder, seeds, np.asarray(yt), np.flatnonzero(np.isin(test, strict)), resamples)
    (folder / "RESULT.json").write_text(json.dumps(result, indent=1, default=lambda v: v.item()))
    print(json.dumps(result, indent=1, default=lambda v: v.item()))


def locked_files():
    mine = [ROOT / "scripts/narrow_hikari/score_hikari.py", ROOT / "scripts/narrow_hikari/hikari.py"]
    return [PROTOCOL, FEATURE_FILE, ARCHIVE, *mine, *earlier.locked_files()[3:]]  # [3:]: all but the ToN-IoT protocol and data


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "rehearse":
        from run_xids_final import dev_labels
        from src.xids.recovery.partitions import mask
        rows = np.sort(np.random.default_rng(5).choice(np.flatnonzero(mask("cic", "inner")), 60000, replace=False))
        d = pd.read_parquet(data.POOL / "cic.parquet", columns=data.PRIMITIVES + ["group"]).iloc[rows].reset_index(drop=True)
        yd = dev_labels("cic")[rows]
        experiment(d, lambda r: yd[r], Path(sys.argv[2]), Path(sys.argv[3]), [11], 50, 1)
    elif step == "lock":
        score.write_lock(LOCK, locked_files())
        print("locked", len(score.check_lock(LOCK)), "files")
    elif step == "run":
        score.check_lock(LOCK)
        table = pd.read_parquet(FEATURE_FILE)
        experiment(table, lambda r: hikari.labels(ARCHIVE, table.uid.to_numpy()[r]), OUT, Path(sys.argv[2]), SEEDS)
    else:
        raise SystemExit(__doc__)
