"""Phase 1. Snapshot protected files and freeze source-only selection for all six runs."""
import json
import sys
from pathlib import Path

from evidence import BASE, ROOT, calibrate, inventory, models, run_name, save, sha
from selective import ALPHA, LEVELS, SEEDS, require


def directory():
    """A rerun must use its own new named subdirectory."""
    if len(sys.argv) == 1:
        return BASE
    require(len(sys.argv) == 2 and sys.argv[1].isalnum(), "Use one alphanumeric rerun name")
    return BASE/"reruns"/sys.argv[1]


def frozen_inputs(out):
    lock = json.loads((out/"manifests/freeze.json").read_text(encoding="utf-8"))
    for name, expected in lock["files"].items():
        require(sha(out/name) == expected, "Changed source freeze " + name)
    for name, expected in lock["implementation"].items():
        require(sha(BASE/"implementation"/name) == expected, "Changed selection code " + name)
    return lock


def freeze(out):
    require(not out.exists() or all(p.name in ("implementation", "tests", "reruns") for p in out.iterdir()),
            "Output exists. Use a fresh rerun name.")
    protected = inventory()
    runs = models()
    files = {}
    audits, validation, verified = [], [], []
    for m in runs:
        name = run_name(m)
        print("Source", name, flush=True)
        policy, audit, detail, holdout = calibrate(m)
        audits.append(audit)
        files[f"calibration/{name}.json"] = policy
        files[f"diagnostics/{name}_source_groups.csv"] = detail
        for c in LEVELS:
            validation.append(dict(run_id=m["run_id"], experiment=m["experiment"], seed=m["seed"],
                                   target_coverage=c/100, original_coverage=holdout[c, "original_tau"],
                                   group_calibrated_coverage=holdout[c, "tau"]))
        for key, value in m["output_hashes"].items():
            verified.append(dict(run_id=m["run_id"], experiment=m["experiment"], seed=m["seed"],
                                 artifact=key, file=m["run_directory"] + "/" + m["output_paths"][key],
                                 verified_sha256=value))
    files["manifests/protected_before.json"] = protected
    files["manifests/verified_inputs.csv"] = verified
    files["group_selection_audit.csv"] = audits
    files["calibration/source_final_validation.csv"] = validation
    for name, data in files.items():
        save(out/name, data)
    lock = dict(scope="E1 and E3 archived cohorts, exploratory only", percent=LEVELS, seeds=SEEDS,
                status="source thresholds frozen before target scoring", alpha=ALPHA,
                target_tuning=False, training=False, tie_key="SHA256 dataset/tie/row_index then row_index",
                fixed_count="floor(N*percent/100)", random="SHA256 dataset/random/seed/row_index",
                endpoints=["selective_risk", "fpr_accepted"], baselines=["confidence", "random"],
                inference="paired bootstrap of feature groups on fixed masks, 1999 draws, 24-test Holm family",
                files={name: sha(out/name) for name in files},
                implementation={name: sha(BASE/"implementation"/name)
                                for name in ("freeze.py", "evidence.py", "selective.py")})
    save(out/"manifests/freeze.json", lock)
    print(f"Locked {len(runs)} policies. Verified {len(verified)} inputs and inventoried {len(protected)} files.")


if __name__ == "__main__":
    freeze(directory())
