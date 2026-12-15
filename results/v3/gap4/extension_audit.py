"""Lineage and read-only six-direction benchmark checks."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
ROOT = V3.parents[1]
sys.path.insert(0, str(ROOT))
from validate_robustness_package import (
    FEATURE_COLS,
    row_input_sha256,
    validate_robustness_dataframe,
    EXPECTED_SEEDS,
    EXPECTED_BUDGETS,
    EXPECTED_ATTACKS,
)

FOLDER = V3 / "gap4_ext"
LOCK = FOLDER / "manifests" / "preflight.json"
NEW = {
    "E2": ("cic", "ton"),
    "E4": ("unsw_src", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw_tgt"),
}
SEEDS = sorted(EXPECTED_SEEDS)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def hashes(files):
    return {
        f.relative_to(ROOT).as_posix(): sha(f)
        for f in files
        if f.is_file() and "__pycache__" not in f.parts
    }


def snapshot():
    return hashes(
        f
        for name in ("src", "scripts", "configs", "docs", "models", "tests")
        for f in (ROOT / name).rglob("*")
    )


def preflight():
    protected = snapshot()
    require(len(protected) == 164, "Protected inventory changed")
    reference = load(ROOT / "results/v4/reassessment/manifests/inputs.json")
    require(
        protected == {k: v["sha256"] for k, v in reference["protected"].items()},
        "Reference content changed",
    )
    inv = pd.read_csv(ROOT / "results/v4/reassessment/tables/run_inventory.csv")
    runs = {}
    inputs = []
    for (e, (src, tgt)), seed in product(NEW.items(), SEEDS):
        tag = f"{e}_s{seed}"
        home = V3 / "gap1/runs" / tag
        model = home / "model"
        a = load(home / "leakage_audit.json")
        require(
            a["passed"]
            and a["violations"] == []
            and all(
                ev["role"] in ("source_train", "source_calibration", "source_val")
                for ev in a["events"]
            ),
            tag + " leakage",
        )
        require(
            load(model / "metadata.json")
            == dict(
                experiment=e,
                seed=seed,
                source=src.split("_")[0],
                target=tgt.split("_")[0],
            ),
            tag + " metadata",
        )
        forest = joblib.load(model / "rf.joblib")
        pre = joblib.load(model / "preprocessor.joblib")
        require(
            forest.n_features_in_ == 6
            and len(forest.estimators_) == forest.n_estimators == 200,
            tag + " model",
        )
        require(list(pre.feature_names_in_) == FEATURE_COLS, tag + " feature order")
        for key in ("domain_ref", "calibrator"):
            joblib.load(model / (key + ".joblib"))
        params = load(model / "risk_config.json")
        require(
            len(params["weights"]) == 3 and 0 <= params["threshold"] <= 1,
            tag + " policy",
        )
        fingerprint = sha(model / "rf.joblib")
        require(
            fingerprint
            == inv[(inv.experiment == e) & (inv.seed == seed)].model_sha256.item(),
            tag + " hash",
        )
        runs[tag] = dict(
            model_hash=fingerprint,
            features=FEATURE_COLS,
            trees=200,
            violations=0,
            source=src,
            target=tgt,
        )
        inputs.extend(home.rglob("*"))
    for d in ("cic", "ton", "unsw_src", "unsw_tgt"):
        inputs.extend(
            [V3 / "gap1/cache" / (d + suffix) for suffix in (".parquet", "_y.npy")]
        )
    inputs.extend(
        [
            HERE / "phase3/attack_flow_results.csv",
            V3 / "gap5/phase3/shap_reliability_v3.csv",
        ]
    )
    inputs.extend((V3 / "gap5/phase2").glob("E*_s*.csv"))
    info = dict(protected=protected, models=runs, inputs=hashes(inputs))
    if LOCK.exists():
        require(load(LOCK) == info, "Existing preflight lock differs")
    else:
        write(LOCK, info)
    print(
        "Verified",
        len(runs),
        "bundles and",
        len(protected),
        "protected files",
        flush=True,
    )


def verify():
    lock = load(LOCK)
    require(snapshot() == lock["protected"], "Protected files changed")
    require(
        all(sha(ROOT / f) == h for f, h in lock["inputs"].items()),
        "Bundle or archive changed",
    )
    return dict(
        protected_file_count=len(lock["protected"]),
        all_unchanged=True,
        preflight_sha256=sha(LOCK),
    )


if __name__ == "__main__":
    preflight()
