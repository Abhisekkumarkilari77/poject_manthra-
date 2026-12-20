"""Matched refit of the original F6 random forest configuration."""
from functools import lru_cache
import json
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from .data import ROOT, PAIRS, checked, labels, load, digest
from .models import operating_points


def compare(out):
    from .evaluation import read_manifest, metrics, passed, comparisons

    manifest = read_manifest(out)
    reports = out / "reports"
    gates = pd.read_csv(reports / "CLASSIFIER_GATE_RESULTS.csv")
    config = ROOT / "configs/experiment_config.yaml"
    params = yaml.safe_load(config.read_text())["model"]
    if params.pop("name") != "random_forest":
        raise ValueError("Expected registered RF configuration")
    rows = []
    cohort = lru_cache(None)(load)

    @lru_cache(None)
    def f6(role):
        return pd.read_parquet(checked(role, "matrix")).to_numpy(float)

    for b in manifest["bundles"]:
        if b["target"] is not None:
            continue
        role, seed = b["source"], b["seed"]
        d = cohort(role)
        with np.load(out / (b["bundle"] + ".npz")) as a:
            tr, c, v = (a[k] for k in ("train", "cal", "val"))
        x = f6(role)[d.rows]
        clf = RandomForestClassifier(**params, random_state=seed, n_jobs=1).fit(
            x[tr], labels(role, d, tr)
        )
        cal = IsotonicRegression(out_of_bounds="clip").fit(
            clf.predict_proba(x[c])[:, 1], labels(role, d, c)
        )

        def score(raw):
            return cal.predict(clf.predict_proba(raw)[:, 1])

        choices = list(operating_points(labels(role, d, v), score(x[v])))
        for exp in b["experiments"]:
            target = PAIRS[exp][1]
            file = gates[
                (gates.protocol == "S")
                & (gates.seed == seed)
                & (gates.experiment == exp)
            ].prediction_file.iloc[0]
            with np.load(out / "predictions" / file) as a:
                ids = a["rows"]
            p = score(f6(target)[ids])
            y = np.load(checked(target, "labels"), mmap_mode="r")[ids]
            path = out / "predictions" / f"F6_{exp}_{seed}.npz"
            np.savez_compressed(path, rows=ids, labels=y, probability=p)
            for choice in choices:
                row = metrics(y, p, choice["threshold"])
                rows.append(
                    dict(
                        experiment=exp,
                        seed=seed,
                        protocol="F6",
                        cap=choice["cap"],
                        threshold=choice["threshold"],
                        feasible=choice["feasible"],
                        prediction_file=path.name,
                        gate_pass=passed(row),
                        **row,
                    )
                )
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(reports / "F6_MATCHED_REFIT.csv", index=False)
        comparisons(pd.concat([gates, frame], ignore_index=True), reports)
        (reports / "BASELINE_CONFIG.json").write_text(
            json.dumps(
                dict(
                    parameters=params,
                    calibration="isotonic",
                    code=digest(ROOT / "src/hybrid/baseline.py"),
                    configuration=digest(config),
                ),
                indent=2,
            )
        )
