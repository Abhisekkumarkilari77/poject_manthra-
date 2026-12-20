"""Verify the six-direction classification release and independently replay its gates."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.cohort_evidence import sample_digest
from src.evaluation.metrics import classification_metrics
from src.evaluation.replay import load_bundle, sealed_runs
from src.utils.experiment_manifest import canonical_digest
from src.utils.io import load_yaml

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
EXPECTED = {(e, s) for e in EXPERIMENTS for s in (11, 22, 42)}
TABLES = {"main_results": 1, "within_results": 1, "ablation_results": 35,
          "selective_results": 9, "feature_compatibility": 6, "domain_shift_report": 6}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_masks(pred, rows, masks):
    y = pred.actual_label.to_numpy()
    label = pred.predicted_label.to_numpy()
    hard = pred.hard_invalid.to_numpy()
    require(np.array_equal(pred.target_row_index, np.arange(len(y))), "Target order mismatch")
    require(np.array_equal(hard, masks["hard_invalid"]), "Hard-invalid flags disagree")
    require(np.array_equal(pred.accept, masks["main"]), "Main acceptance mismatch")
    require(len(rows) == len(set(rows.mask_id)) == 45, "Unexpected mask inventory")
    for key in ("run_id", "model_hash", "feature_mapping_hash", "target_cohort_sha256", "data_mode"):
        require(rows[key].nunique() == 1 and pred[key].eq(rows[key].iloc[0]).all(),
                f"Prediction identity mismatch in {key}")
    require(set(masks.keys()) == set(rows.mask_id) | {"hard_invalid"}, "Missing masks")
    benign = y == 0
    fpr = (label[benign] == 1).mean()
    for row in rows.itertuples():
        mask = masks[row.mask_id]
        require(mask.dtype == bool and mask.shape == y.shape, "Invalid mask array")
        if row.mask_id == "rf_no_abstention":
            require(mask.all(), "RF baseline must accept all")
        else:
            require(not (hard & mask).any(), "Hard-invalid flow accepted")
        if row.mask_id in ("A7_U_D_V_frozen", "A7_U_D_V_0.8", "qacs_three_signal_0.8"):
            require(np.array_equal(mask, pred.accept), "Deployed policy coverage mismatch")
        risk = (label[mask] != y[mask]).mean() if mask.any() else np.nan
        b = mask & benign
        accepted_fpr = label[b].mean() if b.any() else np.nan
        expected = [mask.mean(), risk, fpr, accepted_fpr, mask.sum(), (~mask).sum()]
        actual = [row.coverage, row.selective_risk, row.fpr_all, row.fpr_accepted,
                  row.n_accepted, row.n_inspect]
        require(np.allclose(expected, actual, rtol=0, atol=1e-12, equal_nan=True),
                f"Metric mismatch for {row.mask_id}")
        require(row.risk_status == ("defined" if mask.any() else "undefined_zero_accepted"),
                "Wrong undefined risk status")


def verify_release(root=ROOT):
    runs = sealed_runs(root)
    require(set(runs) == EXPECTED, "Expected six completed real runs")
    tables = root / "results/tables"
    shared = {name: pd.read_csv(tables / f"{name}.csv")
              for name in TABLES if name != "within_results"}
    raw = shared["main_results"]
    controls = raw.experiment.str.startswith("WITHIN_")
    shared.update(main_results=raw[~controls], within_results=raw[controls])
    for key, frame in shared.items():
        require(len(frame) == len(EXPECTED) * TABLES[key], f"Unexpected release size for {key}")
        require(frame.data_mode.eq("real").all(), f"Non-real rows in {key}")
        require(frame.feature_mapping_hash.nunique() == 1, f"Mixed mappings in {key}")
    output = []
    for (exp, seed), m in sorted(runs.items()):
        run = root / m["run_directory"]
        paths = {k: run / v for k, v in m["output_paths"].items()}
        cfg = m["run_config"]
        require(cfg["model_config"] == load_yaml(root / "configs/model_config.yaml"),
                "Model configuration changed")
        require(canonical_digest(cfg["mapping"]) == canonical_digest(load_yaml(root / "configs/feature_mapping.yaml")),
                "Feature mapping changed")
        bundle, test = load_bundle(m, root)
        parts = {}
        for key, count in TABLES.items():
            part = shared[key].loc[shared[key].run_id == m["run_id"]].reset_index(drop=True)
            require(len(part) == count, f"Missing rows for {exp}/{seed}/{key}")
            for field in ("seed", "model_hash", "feature_mapping_hash"):
                require(part[field].eq(m[field]).all(), f"Changed {field}")
            frozen = pd.read_csv(paths[key])
            pd.testing.assert_frame_equal(part[frozen.columns], frozen, check_dtype=False,
                                          rtol=0, atol=1e-12, check_exact=False)
            parts[key] = part
        audit = json.loads(paths["leakage_audit"].read_text(encoding="utf-8"))
        live_audit = root / "results/reports" / f"{exp}_s{seed}_leakage_audit.json"
        require(audit == json.loads(live_audit.read_text(encoding="utf-8"))
                and audit["passed"] and not audit["violations"], "Leakage audit failed")
        observed = {(e["event"], e["role"]) for e in audit["events"]}
        required = {("forest_training", "source_train"),
                    ("probability_calibration", "source_calibration"),
                    ("preprocessing_fit", "source_train"),
                    ("classification_threshold_selection", "source_val"),
                    ("final_evaluation", "source_final_validation"),
                    ("final_evaluation", "target_test")}
        require(required <= observed, "Missing four-way audit events")
        published = root / "results/predictions" / f"{exp}_s{seed}.csv"
        # The shared CSV may differ in float formatting from the frozen slice.
        pred = pd.read_csv(paths["target_predictions"])
        live = pd.read_csv(published)
        pd.testing.assert_frame_equal(pred, live, rtol=0, atol=1e-12, check_exact=False)
        del live
        require(len(pred) == len(test.y) and len(pred) > 0, "Wrong target cohort size")
        require(np.array_equal(pred.actual_label, test.y), "Changed target labels")
        require(pred.run_id.eq(m["run_id"]).all(), "Wrong target predictions")
        decision = bundle["system"].decide(test.raw)
        for col, name in (("attack_probability", "p"), ("predicted_label", "label"),
                          ("hard_invalid", "hard_invalid"), ("risk", "R"), ("accept", "accept")):
            require(np.array_equal(pred[col].to_numpy(dtype=decision[name].dtype), decision[name]),
                    f"Frozen model replay mismatch in {col}")
        main = parts["main_results"].iloc[0]
        control = parts["within_results"].iloc[0]
        val = bundle["s_fval"]
        require(control.experiment == "WITHIN_" + exp and control.target == m["source"]
                and control.target_cohort_sha256 == sample_digest(val.raw, val.y)
                and control.decision_threshold == main.decision_threshold
                and control.partition == "source_final_validation", "Unmatched within control")
        for row, split, p in ((main, test, decision["p"]),
                              (control, val, bundle["system"].decide(val.raw)["p"])):
            metrics = classification_metrics(split.y, p, row.decision_threshold)
            require(all(np.isclose(row[k], v, rtol=0, atol=1e-12) for k, v in metrics.items()),
                    "Replayed classification metrics disagree")
        combined = pd.concat([parts[k] for k in ("main_results", "ablation_results",
                                                  "selective_results")], ignore_index=True)
        with np.load(paths["acceptance_masks"], allow_pickle=False) as masks:
            verify_masks(pred, combined, masks)
        evidence = {"experiment": exp, "seed": seed, "run_id": m["run_id"],
                    "manifest_digest": canonical_digest(m), "rows": len(pred),
                    "masks_checked": len(combined), "undefined_risks": int((combined.n_accepted == 0).sum()),
                    "classification_replayed": True, "leakage_passed": True}
        output.append(evidence)
        print(f"{exp} s{seed} verified {len(pred)} target rows and {len(combined)} masks", flush=True)
    return pd.DataFrame(output)


if __name__ == "__main__":
    verify_release().to_csv(ROOT / "results/tables/cohort_verification.csv", index=False)
