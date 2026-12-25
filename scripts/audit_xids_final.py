"""Data integrity and leakage checks for the final study. Writes results/xids/final/audit.json and near_copies.csv."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.utils.label_vault import assert_disjoint, file_sha256  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.final import CFG, LOCK, MASK, OUT, dev_labels, final_labels, groups, is_holdout, rows  # noqa: E402

if __name__ == "__main__":
    lock, chosen = json.loads(LOCK.read_text()), json.loads((OUT / "frozen.json").read_text())["selected"]
    record = dict(locked_files=len(lock["outputs"]), locked_files_changed=[p for p, h in lock["outputs"].items() if file_sha256(ROOT / p) != h], datasets={})
    out = []
    for name, exp in (("cic", "E01"), ("unsw", "E02")):
        flows, held, y, truth = data.flows(name), is_holdout(name), dev_labels(name), final_labels(name)
        key = pd.util.hash_pandas_object(pd.DataFrame(flows[:, 1:]), index=False).to_numpy()
        overlap = 0
        for seed in CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]:
            r = rows(name, seed)
            assert_disjoint({k: np.unique(groups(name)[v]) for k, v in r.items()})
            overlap += int(held[np.r_[r["train"], r["validation"], r["dev"]]].sum())
            near = np.isin(key[r["final"]], key[r["train"]])
            bundle, x, t = joblib.load(OUT / f"models_{name}_{seed}.joblib"), features(flows[r["final"]]), truth[r["final"]]
            for m in ("lightgbm", chosen["g9"], chosen["g11"]):
                h = bundle[m].predict(x)
                out.append(dict(experiment=exp, seed=seed, model=m, near_copy_share=near.mean(), macro_f1_all=f1_score(t, h, average="macro"),
                                macro_f1_without_near_copies=f1_score(t[~near], h[~near], average="macro")))
        record["datasets"][name] = dict(rows=len(flows), holdout_rows=int(held.sum()), finite=bool(np.isfinite(flows).all()), non_negative=bool((flows >= 0).all()),
                                        labels_binary=bool(np.isin(truth, (0, 1)).all()), holdout_labels_masked=bool((y[held] == MASK).all()),
                                        holdout_rows_in_development=overlap)
    pd.DataFrame(out).to_csv(OUT / "near_copies.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    print(json.dumps(record, indent=1), "\n", pd.DataFrame(out).groupby(["experiment", "model"]).mean(numeric_only=True).round(3).to_string())
