"""Paired Gap 5 sensitivity analysis with local source donors."""
import os
import sys
import json
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance
from src.explainability.reliability import topk
from src.explainability.conditional_separation import separation_estimate
from src.hybrid.data import digest

OUT = ROOT / "results/proposed_gaps"


def local_masks(x, columns, train, k=16):
    """Match on retained columns only, replacing top features jointly."""
    n, width = x.shape
    if len(train) < k:
        raise ValueError("Insufficient source reference rows")
    masks = np.broadcast_to(x[:, None], (n, k, width)).copy()
    keys, group = np.unique(np.sort(columns, axis=1), axis=0, return_inverse=True)
    for i, deleted in enumerate(keys):
        ids = np.flatnonzero(group.ravel() == i)
        keep = np.setdiff1d(np.arange(width), deleted)
        # Both matrices are already transformed by the same frozen preprocessor.
        tree = cKDTree(train[:, keep])
        donors = tree.query(x[np.ix_(ids, keep)], k=list(range(1, k + 1)))[1]
        masks[ids[:, None, None], np.arange(k)[None, :, None], deleted] = train[
            donors[:, :, None], deleted
        ]
    return masks


def main():
    rows = []
    for exp, _, _, seed, bundle, test in iter_all_18_bundles():
        tag = f"{exp}_s{seed}"
        path = OUT / "replay" / (tag + ".npz")
        meta = json.loads(path.with_suffix(".json").read_text())
        if (
            digest(path) != meta["digest"]
            or provenance(exp, seed, bundle) != meta["identity"]
        ):
            raise ValueError("Unpaired local SHAP replay")
        system = bundle["system"]
        system.clf.n_jobs = 1
        with np.load(path) as cache:
            ids, pred = cache["ids"], cache["prediction"]
            x = np.asarray(system.pre.transform(test.raw.iloc[ids]), float)
            raw = system.clf.predict_proba(x)[:, 1]
            if not np.allclose(
                raw, cache["raw"], rtol=0, atol=1e-12
            ) or not np.array_equal(test.y[ids], cache["labels"]):
                raise ValueError("Local SHAP cohort changed")
            masks = local_masks(x, topk(cache["phi"], 3), bundle["s_train"].X)
            raw_masked = system.clf.predict_proba(masks.reshape(-1, x.shape[1]))[:, 1]
            masked = (
                system.cal.predict(raw_masked) if system.cal is not None else raw_masked
            )
            reference = masked.reshape(len(x), -1).mean(1)
            signed = (2 * pred.astype(float) - 1) * (cache["probability"] - reference)
            stats = separation_estimate(signed, pred == test.y[ids])
            rows.append(
                dict(
                    experiment=exp,
                    seed=seed,
                    replay_hash=meta["digest"],
                    local_separation=stats["separation"],
                    local_status=stats["status"],
                )
            )
            print(tag, stats["separation"], flush=True)
    table = pd.DataFrame(rows)
    if len(table) != 18 or table.duplicated(["experiment", "seed"]).any():
        raise ValueError("Incomplete sensitivity experiment")
    table.to_csv(OUT / "gap5_local.csv", index=False)


if __name__ == "__main__":
    main()
