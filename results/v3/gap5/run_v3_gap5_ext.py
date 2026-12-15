"""Run the V3 paired SHAP protocol against the validated six-direction archive."""
import os, sys, time, json, argparse, hashlib
from pathlib import Path
from functools import lru_cache
from itertools import product

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "gap4"), str(HERE.parents[2])]
from extension_audit import (
    V3,
    ROOT,
    LOCK,
    NEW,
    SEEDS,
    require,
    verify,
    write,
    load,
    sha as digest,
)
from paired_replay import (
    FEATURES,
    CONDITIONS,
    ADV,
    check_rows,
    noise_control,
    background_check,
    sha,
)
from src.data.preprocessing import build_source_four_way
from sklearn.neighbors import NearestNeighbors
from src.explainability.shap_explainer import RFShap
import joblib, shap
import numpy as np
import pandas as pd
import paired_metrics
from background_shap import explain

OUT = V3 / "gap5_ext"
ARCHIVE = V3 / "gap4_ext/phase3/attack_flow_results_6dir.csv"


def archive():
    a = load(V3 / "gap4_ext/phase2/integrity_audit_6dir.json")
    require(
        a["passed"] and digest(ARCHIVE) == a["archive_sha256"],
        "Validate the Gap 4 archive first",
    )
    frame = pd.read_csv(ARCHIVE, dtype={"target_group_hash": str})
    frame["record_index"] = np.arange(len(frame))
    require(
        len(frame) == 43200 and frame.perturbation_valid.eq(True).all(),
        "Missing valid comparisons",
    )
    return frame


@lru_cache(maxsize=4)
def data(name):
    d = V3 / "gap1/cache"
    return pd.read_parquet(d / (name + ".parquet"))[FEATURES], np.load(
        d / (name + "_y.npy")
    )


def fingerprint():
    files = [
        Path(__file__),
        HERE / "background_shap.py",
        HERE / "paired_metrics.py",
        HERE / "paired_replay.py",
        ARCHIVE,
        LOCK,
        V3 / "gap1/feature_mapping_v3.yaml",
    ]
    return hashlib.sha256(
        ("".join(digest(f) for f in files) + shap.__version__ + np.__version__).encode()
    ).hexdigest()


def seed_run(e, s, g, threads, signature, native):
    tag = f"{e}_s{s}"
    path = OUT / f"phase2/{tag}.csv"
    meta = OUT / f"phase1/{tag}.json"
    if path.exists() and meta.exists() and path.with_suffix(".json").exists():
        seal = load(path.with_suffix(".json"))
        if (
            seal["csv_sha256"] == digest(path)
            and seal["lineage_sha256"] == digest(meta)
            and load(meta)["identity"] == signature
            and load(meta)["native"] == native
        ):
            print("Verified checkpoint", tag, flush=True)
            return
    t = time.perf_counter()
    parent = load(LOCK)["models"][tag]
    src, tgt = NEW[e]
    X, y = data(src)
    raw, labels = data(tgt)
    check_rows(raw, labels, g, parent["model_hash"])
    ids, rev = np.unique(g.orig_flow_id.to_numpy(), return_inverse=True)
    require(
        len(ids) == 200 and len(g) == 2400 and (np.bincount(rev) == 12).all(),
        "Bad pairing",
    )
    folder = V3 / "gap1/runs" / tag / "model"
    rf = joblib.load(folder / "rf.joblib")
    pre = joblib.load(folder / "preprocessor.joblib")
    _, train, _, _, fval = build_source_four_way(X, y, FEATURES, [], seed=s)
    require(
        np.array_equal(pre.transform(train.raw), train.X), "Frozen scaling mismatch"
    )
    explainer = RFShap(rf, train.X, max_bg=200, seed=s, feature_names=FEATURES)
    expected = sha(
        train.X[np.random.default_rng(s).choice(len(train.X), 200, replace=False)]
    )
    background_check(explainer, expected)
    base = raw.iloc[ids].reset_index(drop=True)
    noisy = noise_control(base, s)
    x = pre.transform(base)
    neighbor = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(fval.X)
    match = neighbor.kneighbors(x, return_distance=False).ravel()
    source_ids = np.random.default_rng(s + 20000).choice(
        len(fval.X), 200, replace=False
    )
    originals = [
        fval.raw.iloc[source_ids],
        base,
        noisy,
        fval.raw.iloc[match],
        g[FEATURES],
    ]
    matrices = [
        fval.X[source_ids],
        x,
        pre.transform(noisy),
        fval.X[match],
        pre.transform(g[FEATURES]),
    ]
    unique, inv = np.unique(
        np.vstack(matrices).astype(np.float32), axis=0, return_inverse=True
    )
    print(tag, len(unique), "unique input vectors", flush=True)
    if native:
        attrs = explainer.phi(unique)
        checks = dict(checked=len(unique), max_abs_difference=0.0)
    else:
        attrs, checks = explain(explainer, unique, threads)
    background_check(explainer, expected)
    lineage = dict(
        experiment=e,
        seed=s,
        run_id=tag,
        model_hash=parent["model_hash"],
        n_estimators=len(rf.estimators_),
        features=FEATURES,
        feature_mapping_hash=digest(V3 / "gap1/feature_mapping_v3.yaml"),
        preprocessor_sha256=digest(folder / "preprocessor.joblib"),
        bg_sha256=expected,
        bg_hash=expected[:16],
        data_mode="real",
        input_file_sha256=digest(ARCHIVE),
        unique_scaled_inputs=len(unique),
        shap_version=shap.__version__,
        output="probability",
        perturbation="interventional",
        background_partition="source_train",
        max_bg=200,
        native=native,
        identity=signature,
        verification=checks,
        noise_sd=0.05,
    )
    write(meta, lineage)
    old = paired_metrics.OUT
    try:
        paired_metrics.OUT = OUT
        paired_metrics.export_pairs(
            tag,
            lineage,
            g,
            ids,
            source_ids,
            match,
            rev,
            originals,
            matrices,
            np.split(attrs[inv], np.cumsum([len(m) for m in matrices])[:-1]),
            rf,
            explainer.bg.mean(axis=0),
        )
    finally:
        paired_metrics.OUT = old
    print(tag, "done", round(time.perf_counter() - t, 1), "seconds", checks, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--native",
        action="store_true",
        help="Use the unbatched RFShap backend on every unique row",
    )
    p.add_argument("--pairs-only", action="store_true")
    args = p.parse_args()
    verify()
    frame = archive()
    ident = fingerprint()
    for e, s in product(NEW, SEEDS):
        g = frame[(frame.experiment == e) & (frame.seed == s)].sort_values(
            ["orig_flow_id", "record_index"]
        )
        seed_run(e, s, g, args.threads, ident, args.native)
    if not args.pairs_only:
        from extension_analysis import report

        report(frame, ident)


if __name__ == "__main__":
    main()
