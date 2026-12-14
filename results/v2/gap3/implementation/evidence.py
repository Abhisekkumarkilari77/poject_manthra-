"""Read sealed evidence, isolate calibration, and write only new Gap 3 artifacts."""
import hashlib
import json
import os
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import joblib
import numpy as np
import pandas as pd
import scipy.stats
from selective import DIRECTIONS, LEVELS, SEEDS, gate, group_ids, require, source_cutoffs, validate_splits
# Avoid importing optional neural backends and their cache writers for the sealed kNN checkpoints.
skip_neural = "torch" not in sys.modules
if skip_neural:
    sys.modules["torch"] = None
try:
    import src.defense.domain_score
    from src.evaluation.replay import (ConstraintValidator, FrozenPipeline, QACSConfig, QACSIDS,
                                       load_yaml, sample_digest, sealed_runs, uncertainty, verify_forest,
                                       verify_outputs)
finally:
    if skip_neural:
        del sys.modules["torch"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory():
    paths = [p for name in ("models", "results", "src", "scripts", "configs", "docs", "tests")
             for p in (ROOT/name).rglob("*") if p.is_file() and not p.is_relative_to(BASE)]
    return {p.relative_to(ROOT).as_posix(): {"size": p.stat().st_size, "sha256": sha(p)}
            for p in sorted(paths)}


def save(path, obj):
    """All exports use exclusive creation. Never replace a previous result."""
    require(path.resolve().is_relative_to(BASE), "Output outside Gap 3")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        with path.open("xb") as dest:
            np.savez_compressed(dest, **obj)
    elif path.suffix == ".csv":
        pd.DataFrame(obj).to_csv(path, index=False, mode="x", encoding="utf-8", lineterminator="\n")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as dest:
            if path.suffix == ".json":
                json.dump(obj, dest, sort_keys=True, indent=2, allow_nan=False)
                dest.write("\n")
            else:
                dest.write(obj)


def paths(m):
    return {k: ROOT/m["run_directory"]/v for k, v in m["output_paths"].items()}


def models():
    all_runs = sealed_runs(ROOT)
    selected = [all_runs[exp, seed] for exp in DIRECTIONS for seed in SEEDS]
    for m in selected:
        require((m["source"], m["target"]) == DIRECTIONS[m["experiment"]], "Wrong direction")
        require(m["schema_version"] == 2, "Only sealed schema 2 runs")
        errors = verify_outputs(m, ROOT)
        require(not errors, str(errors))
    return selected


def restore(m):
    f = paths(m)
    cfg = m["run_config"]
    constraints = ROOT/"configs/constraints.yaml"
    require(load_yaml(constraints) == cfg["constraints"], "Constraints mismatch")
    # Only load project-owned, hash-verified checkpoints.
    for key in ("model_rf", "model_domain", "model_preprocessor", "model_calibrator", "evaluation_inputs"):
        require(sha(f[key]) == m["output_hashes"][key], "Integrity failure " + key)
    rf = joblib.load(f["model_rf"])
    verify_forest(rf, cfg["model_config"], m["seed"], f["run_metadata"])
    require(len(rf.estimators_) == 200, "Wrong tree count")
    return QACSIDS(FrozenPipeline(joblib.load(f["model_preprocessor"])).freeze(), rf,
                   joblib.load(f["model_calibrator"]), uncertainty, joblib.load(f["model_domain"]),
                   ConstraintValidator(str(constraints)), QACSConfig(**cfg["policy"]))


def run_name(m):
    return m["experiment"] + "_s" + str(m["seed"])


def identity(m):
    return {k: m[k] for k in ("experiment", "source", "target", "seed", "run_id",
                              "model_hash", "feature_mapping_hash")}


def calibrate(m):
    """NPZ is lazy. Only source arrays are accessed in this phase."""
    f = paths(m)
    model = restore(m)
    with np.load(f["evaluation_inputs"], allow_pickle=False) as data:
        columns = data["columns"].tolist()
        require(columns == m["run_config"]["feature_order"] and len(columns) == 6, "Feature order")
        frame = pd.DataFrame(data["source"], columns=columns)
        y = data["source_labels"]
    require(np.isin(y, [0, 1]).all() and len(y) == len(frame), "Source labels")
    groups = group_ids(frame)
    source = m["source_split_manifest"]["bundle"]
    tag = m["experiment"] + "_" + m["source"]
    digest = hashlib.sha256(repr((tag, m["seed"], columns, list(frame.dtypes))).encode())
    digest.update(groups.tobytes())
    digest.update(y.astype(np.int64).tobytes())
    require(digest.hexdigest() == source["cohort_sha256"], "Source cohort mismatch")
    parts = {r: np.load(f["partition_" + r], allow_pickle=False)
             for r in ("train", "calibration", "selection", "final_validation")}
    n_groups = validate_splits(groups, parts)
    idx = parts["selection"]
    d = model.decide(frame.iloc[idx].reset_index(drop=True))
    cutoffs, grouping = source_cutoffs(d["R"], d["hard_invalid"], groups[idx], role="source_selection")
    keys, first, inverse, counts, valid = grouping
    attacks = np.bincount(inverse, weights=y[idx]).astype(int)
    mass = np.where(valid, counts, 0)
    before, after = mass/mass.sum(), valid.astype(float)/valid.sum()
    require(np.isclose(after.sum(), 1) and after.max() <= before.max(), "Mass correction failure")
    detail = pd.DataFrame(dict(group_id=[f"{k:016x}" for k in keys], rows=counts,
                               benign=counts-attacks, attacks=attacks, risk=d["R"][first],
                               eligible=valid, row_share=counts/len(idx), mass_before=before, mass_after=after))
    info = dict(**identity(m), source_cohort_sha256=source["cohort_sha256"])
    audit = dict(**info, source_rows=len(y), selection_rows=len(idx), selection_groups=len(keys),
                 eligible_groups=int(valid.sum()), ineligible_rows=int(len(idx)-mass.sum()),
                 largest_group_id=detail.group_id.iloc[counts.argmax()], largest_group_rows=int(counts.max()),
                 max_row_share=float(counts.max()/len(idx)), max_mass_before=float(before.max()),
                 max_mass_after=float(after.max()), effective_groups_before=float(1/(before @ before)),
                 effective_groups_after=int(valid.sum()), attack_rows=int(attacks.sum()),
                 benign_rows=int(len(idx)-attacks.sum()), attack_share_before=float(before @ (attacks/counts)),
                 attack_share_after=float(after @ (attacks/counts)), overlapping_rows=0, overlapping_groups=0)
    audit.update({r+"_groups": count for r, count in n_groups.items()})
    audit.update({r+"_rows": len(index) for r, index in parts.items()})
    frozen = dict(**info, feature_order=columns, engine=m["run_config"]["policy"],
                  selection_sha256=m["output_hashes"]["partition_selection"],
                  source_role="source_selection", cutoffs=cutoffs,
                  method="inclusive inverse empirical CDF, one vote per eligible feature group")
    # No final-validation values enter cutoffs.
    test = parts["final_validation"]
    final = model.decide(frame.iloc[test].reset_index(drop=True))
    validation = {(c, key): gate(final["R"], final["hard_invalid"], cutoffs[str(c)][key]).mean()
                  for c in LEVELS for key in ("tau", "original_tau")}
    return frozen, audit, detail, validation


def replay_target(m, frozen):
    require(frozen["run_id"] == m["run_id"] and frozen["model_hash"] == m["model_hash"]
            and frozen["engine"] == m["run_config"]["policy"], "Wrong freeze")
    f = paths(m)
    model = restore(m)
    with np.load(f["evaluation_inputs"], allow_pickle=False) as data:
        require(data["columns"].tolist() == frozen["feature_order"], "Changed target columns")
        frame = pd.DataFrame(data["target"], columns=frozen["feature_order"])
    d = model.decide(frame)
    require(np.isfinite(d["p"]).all(), "Invalid model probabilities")
    return d, frame


def outcomes(m, frame, d, masks, frozen):
    """Read ground truth only after both kinds of masks have been constructed."""
    f = paths(m)
    with np.load(f["evaluation_inputs"], allow_pickle=False) as data:
        y = data["target_labels"]
    target_hash = sample_digest(frame, y)
    main = pd.read_csv(f["main_results"]).iloc[0]
    require(main.target_cohort_sha256 == target_hash and main.model_hash == m["model_hash"]
            and main.run_id == m["run_id"] and main.source_cohort_sha256 == frozen["source_cohort_sha256"],
            "Lineage mismatch")
    cols = ["target_row_index", "actual_label", "predicted_label", "risk", "accept", "hard_invalid"]
    saved = pd.read_csv(f["target_predictions"], usecols=cols)
    for name, expected in zip(cols, (np.arange(len(y)), y, d["label"], d["R"], d["accept"], d["hard_invalid"])):
        require(np.array_equal(saved[name].to_numpy(dtype=expected.dtype), expected, equal_nan=True),
                "Replay mismatch " + name)
    old = pd.read_csv(f["selective_results"])
    with np.load(f["acceptance_masks"], allow_pickle=False) as previous:
        require(np.array_equal(d["accept"], previous["main"]), "Main mask mismatch")
        for c in LEVELS:
            key = "qacs_three_signal_" + str(c/100)
            row = old[old.mask_id == key].iloc[0]
            require(np.isclose(row.source_threshold, frozen["cutoffs"][str(c)]["original_tau"],
                               rtol=0, atol=1e-12), "Original cutoff mismatch " + key)
            require(np.array_equal(masks["original_"+str(c)], previous[key]), "Original mask mismatch " + key)
    return y, target_hash
