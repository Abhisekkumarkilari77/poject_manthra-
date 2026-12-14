"""Offline explanation replay. Reads only the six sealed runs and fixed evaluation records."""
import os
import sys
import json
import hashlib
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLCONFIGDIR"] = str(OUT / ".plot_cache")
import numpy as np
import pandas as pd

RUNS = tuple(product(("E1", "E3"), (11, 22, 42)))
FEATURES = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]
SOURCE = OUT.parent / "gap4/phase3/attack_flow_results.csv"
INPUT_SHA = "7c1570d071fe412b754fd108ce97f70df6bf3a533c49f70594702db5c27a0f82"
CONTROLS = ("clean_source", "small_noise", "cross_benchmark")
ADV = "valid_adversarial"
CONDITIONS = (*CONTROLS, ADV)
PROTECTED = ("src", "scripts", "configs", "docs", "models", "tests")
EXTRAS = (
    "results/v3/gap3",
    "results/v3/gap4",
    "results/manifests",
    "results/runs/gap_evidence",
    "results/tables/hypotheses_outcome.csv",
    "results/tables/shap_reliability.csv",
    "results/tables/shap_pair_manifest.csv",
    "results/tables/xai_latency.csv",
    "results/tables/xai_latency_flows.csv",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def snapshot():
    files = {}
    for folder in PROTECTED + EXTRAS:
        base = ROOT / folder
        require(base.exists(), "Missing " + folder)
        for f in sorted([base] if base.is_file() else base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                files[f.relative_to(ROOT).as_posix()] = digest(f)
    require(sum(k.split("/")[0] in PROTECTED for k in files) == 164, "Protected inventory changed")
    return files


def verify():
    before = json.loads((OUT / "manifests/before.json").read_text())
    after = snapshot()
    changes = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    write_json(
        OUT / "manifests/protected_files_verification.json",
        dict(
            protected_file_count=164,
            all_unchanged=not changes,
            total_files=len(before),
            changed=changes,
            before_sha256=digest(OUT / "manifests/before.json"),
        ),
    )
    require(not changes, "Protected changes: " + str(changes))


def records():
    require(digest(SOURCE) == INPUT_SHA, "Unexpected input archive")
    df = pd.read_csv(SOURCE, dtype={"target_group_hash": str})
    require(
        len(df) == 14400 and set(zip(df.experiment, df.seed)) == set(RUNS), "Unexpected inventory"
    )
    require(
        df.data_mode.eq("real").all()
        and df.n_estimators.eq(200).all()
        and df.perturbation_valid.eq(True).all(),
        "Invalid or unverified record",
    )
    require(
        not df.duplicated(["experiment", "seed", "orig_flow_id", "attack_type", "budget"]).any(),
        "Duplicate comparison",
    )
    df["record_index"] = np.arange(len(df))
    return df


def check_rows(raw, labels, g, expected_model):
    require(list(raw.columns) == FEATURES, "Feature order mismatch")
    require(g.model_hash.eq(expected_model).all(), "Wrong model")
    require(pd.api.types.is_integer_dtype(g.orig_flow_id), "Flow ID type")
    ids = g.orig_flow_id.to_numpy()
    require(
        ((ids >= 0) & (ids < len(raw))).all() and (labels[ids] == 1).all(), "Invalid target index"
    )
    selected = raw.iloc[ids].astype(np.float64).round(6)
    groups = pd.util.hash_pandas_object(selected, index=False).to_numpy().astype(str)
    require(np.array_equal(groups, g.target_group_hash.to_numpy()), "Target group mismatch")
    require(np.isfinite(g[FEATURES].to_numpy()).all(), "Nonfinite comparison")
    require(
        np.array_equal([sha(x) for x in g[FEATURES].to_numpy()], g.scored_input_sha256),
        "Scored input SHA mismatch",
    )


def background_check(explainer, expected):
    require(
        explainer.bg.shape == (200, 6)
        and sha(explainer.bg) == expected
        and sha(explainer.exp.data) == expected
        and explainer.bg_hash == expected[:16],
        "Different explainer background",
    )


def noise_control(clean, seed):
    # Independent relative N(0, .05) jitter. Clip below zero and retain count integrality.
    from src.attacks.attack_evaluation import recompute_derived

    x = clean.astype(np.float64).copy()
    factors = np.random.default_rng(seed + 10000).normal(1.0, 0.05, size=(len(x), 3))
    x[FEATURES[:3]] = np.maximum(0, x[FEATURES[:3]].to_numpy() * factors)
    x[FEATURES[1:3]] = x[FEATURES[1:3]].round()
    return recompute_derived(x)


def replay(key):
    from src.evaluation.replay import sealed_runs, load_bundle, canonical_digest
    from src.explainability.shap_explainer import RFShap
    from sklearn.neighbors import NearestNeighbors
    import shap

    exp, seed = key
    tag = f"{exp}_s{seed}"
    m = sealed_runs(ROOT)[key]
    require(
        (m["source"], m["target"]) == {"E1": ("cic", "unsw"), "E3": ("unsw", "cic")}[exp]
        and Path(m["run_directory"])
        .as_posix()
        .startswith("results/runs/gap_evidence/" + tag + "/"),
        "Unexpected parent",
    )
    bundle, test = load_bundle(m, ROOT)
    model = bundle["system"]
    parent = bundle["lineage"]
    require(
        all(parent[k] == m[k] for k in ("model_hash", "feature_mapping_hash", "run_id")),
        "Parent mismatch",
    )
    f = records()
    g = f[(f.experiment == exp) & (f.seed == seed)].sort_values(["orig_flow_id", "record_index"])
    check_rows(test.raw, test.y, g, parent["model_hash"])
    ids, rev = np.unique(g.orig_flow_id.to_numpy(), return_inverse=True)
    require(
        len(ids) == 200
        and len(g) == 2400
        and (np.bincount(rev) == 12).all()
        and set(zip(g.attack_type, g.budget))
        == set(product(("label", "score", "transfer"), (25, 50, 100, 250))),
        "Unbalanced observations",
    )
    train, fval = bundle["s_train"], bundle["s_fval"]
    explainer = RFShap(model.clf, train.X, max_bg=200, seed=seed, feature_names=FEATURES)
    expected = sha(train.X[np.random.default_rng(seed).choice(len(train.X), 200, replace=False)])
    background_check(explainer, expected)
    lineage = dict(
        **parent,
        experiment=exp,
        seed=seed,
        n_estimators=len(model.clf.estimators_),
        manifest_sha256=canonical_digest(m),
        bg_hash=explainer.bg_hash,
        bg_sha256=expected,
        preprocessor_sha256=m["output_hashes"]["model_preprocessor"],
        features=FEATURES,
        background_partition="source_train",
        max_bg=200,
        shap_version=shap.__version__,
        output="probability",
        perturbation="interventional",
        top_k=[3, 5],
        input_file_sha256=INPUT_SHA,
    )
    base = test.raw.iloc[ids].reset_index(drop=True)
    noisy = noise_control(base, seed)
    x = test.X[ids]
    neighbor = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=1).fit(fval.X)
    match = neighbor.kneighbors(x, return_distance=False).ravel()
    identity = np.random.default_rng(seed + 20000).choice(len(fval.X), 200, replace=False)
    matrices = [
        fval.X[identity],
        x,
        model.pre.transform(noisy),
        fval.X[match],
        model.pre.transform(g[FEATURES]),
    ]
    all_x = np.vstack(matrices).astype(np.float32)
    require(np.isfinite(all_x).all(), "Invalid transformed samples")
    unique, inv = np.unique(all_x, axis=0, return_inverse=True)
    lineage["unique_scaled_inputs"] = len(unique)
    write_json(OUT / f"phase1/{tag}.json", lineage)
    print(tag, "TreeSHAP inputs:", len(unique), flush=True)
    phi = []
    for start in range(0, len(unique), 160):
        phi.append(explainer.phi(unique[start : start + 160]))
        background_check(explainer, expected)
        if start % 640 == 0:
            print(tag, start + len(phi[-1]), "of", len(unique), flush=True)
    attrs = np.vstack(phi)
    require(attrs.shape == unique.shape and np.isfinite(attrs).all(), "Invalid attributions")
    from paired_metrics import export_pairs

    raw = [fval.raw.iloc[identity], base, noisy, fval.raw.iloc[match], g[FEATURES]]
    export_pairs(
        tag,
        lineage,
        g,
        ids,
        identity,
        match,
        rev,
        raw,
        matrices,
        np.split(attrs[inv], np.cumsum([len(m) for m in matrices])[:-1]),
        model.clf,
        explainer.bg.mean(axis=0),
    )
    print(tag, "finished", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    opt = parser.parse_args()
    if opt.verify:
        verify()
        return
    if not opt.resume:
        write_json(OUT / "manifests/before.json", snapshot())
    verify()
    records()
    keys = [k for k in RUNS if not (opt.resume and (OUT / f"phase2/{k[0]}_s{k[1]}.csv").exists())]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        list(pool.map(replay, keys))
    verify()
    from paired_analysis import analyse

    analyse()
    verify()


if __name__ == "__main__":
    main()
