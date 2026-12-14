"""Measure clean SHAP reliability and per-flow latency from sealed E1/E3 runs."""

import argparse
import hashlib
import json
import shutil
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_gap_evidence import FROZEN_SEEDS, SUPPORTED_EXPERIMENTS, publish_explanations
from scripts.run_pair import evaluate_explanations
from src.evaluation.cohort_evidence import check_shap_lineage
from src.evaluation.replay import EXPLANATION_OUTPUTS, load_bundle, sealed_runs
from src.utils.experiment_manifest import canonical_digest, verify_outputs
from src.utils.run_evidence import _check_timing_tables

TABLES = ("shap_reliability", "shap_pair_manifest", "xai_latency", "xai_latency_flows")
BASE = ROOT / "results/runs/explanations"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def measure(m):
    bundle, test = load_bundle(m, ROOT)
    cfg = m["run_config"]["experiment_config"]
    if cfg["xai"]["background"] != 200 or cfg["xai"]["n_eval_flows"] != 2000:
        raise ValueError("Expected the frozen 200-row background and 2,000-flow sample")
    result = evaluate_explanations(m["experiment"], m["source"], m["target"],
                                   bundle, test, m["seed"], cfg, {"xai"})
    _check_timing_tables(result[2], result[3])
    for rows in result:
        for row in rows:
            for key, value in bundle["lineage"].items():
                if key in row and row[key] != value:
                    raise ValueError(f"Changed {key} during replay")
                row[key] = value
    check_shap_lineage(pd.DataFrame(result[0]), pd.DataFrame(result[1]))
    folder = BASE / m["run_id"] / str(uuid.uuid4())
    folder.mkdir(parents=True)
    hashes = {}
    for name, rows in zip(TABLES, result):
        path = folder / f"{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False, mode="x")
        hashes[name] = sha(path)
    record = {"parent_run_id": m["run_id"], "parent_digest": canonical_digest(m),
              "status": "completed", "conditions": [row["condition"] for row in result[0]],
              "xai": cfg["xai"], "output_hashes": hashes, "command": sys.argv}
    with (folder / "record.json").open("x", encoding="utf-8") as out:
        json.dump(record, out, indent=2)
    print(f"Completed explanation measurements for {m['experiment']} s{m['seed']}", flush=True)


def read_measurements(m):
    records = list((BASE / m["run_id"]).glob("*/record.json"))
    if not records or verify_outputs(m, ROOT):
        raise ValueError(f"Missing explanation records or changed parent {m['run_id']}")
    file = max(records, key=lambda p: p.stat().st_mtime_ns)
    info = json.loads(file.read_text(encoding="utf-8"))
    if info["status"] != "completed" or info["parent_digest"] != canonical_digest(m):
        raise ValueError("Parent run mismatch")
    frames = []
    for name in TABLES:
        path = file.parent / f"{name}.csv"
        if sha(path) != info["output_hashes"][name]:
            raise ValueError(f"Changed measurement {path}")
        frame = pd.read_csv(path)
        for key in ("run_id", "experiment", "seed", "feature_mapping_hash", "model_hash", "data_mode"):
            if not frame[key].eq(m[key]).all():
                raise ValueError(f"Unexpected {key} in {path}")
        frames.append(frame)
    check_shap_lineage(*frames[:2])
    _check_timing_tables(*(f.to_dict("records") for f in frames[2:]))
    check_trigger_masks(m, frames[2], frames[3])
    return frames


def check_trigger_masks(m, summary, timings):
    """Cross-check each timed request against the parent run's frozen decisions."""
    preds_path = ROOT / m["run_directory"] / m["output_paths"]["target_predictions"]
    predictions = pd.read_csv(preds_path, usecols=["target_row_index", "risk", "accept"])
    predictions = predictions.set_index("target_row_index")
    ids = np.random.default_rng(m["seed"]).choice(len(predictions), 2000, replace=False)
    expected = predictions.loc[ids]
    inspect = ~expected.accept.to_numpy()
    risk = expected.risk.to_numpy(dtype=np.float32)
    masks = {"always_on": np.ones_like(inspect), "event_triggered": inspect,
             "risk_triggered": inspect | (risk > m["risk_config"]["tau_e"])}
    digest = hashlib.sha256(json.dumps(ids[inspect].tolist()).encode()).hexdigest()
    for row in summary.itertuples():
        part = timings[timings.explanation_method == row.strategy]
        if (not np.array_equal(part.sample_id, ids)
                or not np.array_equal(part.inspected, inspect)
                or not np.array_equal(part.explained, masks[row.strategy])
                or row.flagged_ids_sha256 != digest):
            raise ValueError(f"Timed decisions do not reproduce for {row.strategy}")


def check_published(runs):
    """Verify release rows against parent-linked measurement records, including missingness."""
    tables = ROOT / "results/tables"
    published = {name: pd.read_csv(tables / f"{name}.csv") for name in TABLES}
    for m in runs.values():
        for name, frozen in zip(TABLES, read_measurements(m)):
            live = published[name]
            live = live[live.run_id == m["run_id"]]
            if name == "shap_reliability":
                live = live[live.condition_status != "not_run"]
            pd.testing.assert_frame_equal(live[frozen.columns].reset_index(drop=True), frozen,
                                          check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    from src.evaluation.evidence_validator import validate_gap6
    errors = validate_gap6(tables / "xai_latency.csv", tables / "xai_latency_flows.csv")
    if errors:
        raise ValueError("; ".join(errors))
    check_shap_lineage(published["shap_reliability"], published["shap_pair_manifest"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=FROZEN_SEEDS)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    runs = sealed_runs(ROOT)
    combined = [[] for _ in TABLES]
    for experiment in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            if args.seed is not None and seed != args.seed and not args.publish:
                continue
            m = runs[experiment, seed]
            if args.publish:
                for dst, frame in zip(combined, read_measurements(m)):
                    dst.extend(frame.to_dict("records"))
            elif not list((BASE / m["run_id"]).glob("*/record.json")):
                measure(m)
            else:
                read_measurements(m)
    if args.publish:
        publish_explanations(*combined, gaps={6})
        check_published(runs)
        folder = BASE / "releases" / str(uuid.uuid4())
        folder.mkdir(parents=True)
        hashes = {}
        for key, relative in EXPLANATION_OUTPUTS.items():
            saved = folder / Path(relative).name
            shutil.copyfile(ROOT / "results" / relative, saved)
            hashes[key] = sha(saved)
        parents = {m["run_id"]: canonical_digest(m) for m in runs.values()}
        with (folder / "release.json").open("x", encoding="utf-8") as out:
            json.dump({"parents": parents, "output_hashes": hashes}, out, indent=2)


if __name__ == "__main__":
    main()
