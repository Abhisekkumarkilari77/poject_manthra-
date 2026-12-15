"""Bind scores to the exact source partitions, frozen models and target samples."""
import importlib.metadata
import platform
import zipfile
import hashlib
import numpy as np
import pandas as pd
from common import (
    OUT,
    ROOT,
    V3,
    G1,
    P,
    MAN,
    CACHE,
    RUNS,
    require,
    table,
    save,
    load,
    sha,
    indexed,
    complete,
    groups,
    digest,
    runid,
)
from common_v3_loader import FEATURES_6, iter_all_18_bundles, snapshot_protected_files
from src.data.feature_mapping import (
    resolve_common_features,
    harmonised_feature_columns,
    load_mapping,
)
from src.evaluation.cohort_evidence import sample_digest
from src.evaluation.replay import sealed_runs
from src.evaluation.metrics import classification_metrics
from src.defense.selective_gate import evaluate_selective
from src.utils.leakage import DataSplit
from src.data.preprocessing import inspect_split_bundle

PARTS = {
    "train": "s_train",
    "calibration": "s_cal",
    "selection": "s_val",
    "final_validation": "s_fval",
}
ZIP = ROOT / "Data_sets/ToN-IoT-Processed-Network.zip"


def recovery():
    r = load(G1 / "recovery.json")
    a = load(G1 / "dataset_manifest.json")["ton"]
    q = load(G1 / "quality/ton_quality.json")
    rows = {m["member"]: m["rows"] for m in r["members"]}
    require(
        len(rows) == 23
        and sum(rows.values()) == r["row_count"] == 22339021
        and r["observed_counts"] == r["expected_counts"]
        and r["counts_match"],
        "ToN recovery totals",
    )
    require(
        q["rows_scanned_by_member"] == rows
        and q["rows_returned"] == 200000
        and a["integrity_check"] == "crc_passed"
        and set(a["selected_csv_members"]) == set(rows),
        "ToN scope",
    )
    mapping = load_mapping(G1 / "feature_mapping_v3.yaml")
    require(
        harmonised_feature_columns(
            resolve_common_features(mapping, ["cic", "unsw", "ton"])
        )
        == FEATURES_6,
        "Feature mapping",
    )
    with zipfile.ZipFile(ZIP) as z:
        require(
            len(z.namelist()) == 23 and set(z.namelist()) == set(rows),
            "Member mismatch",
        )
        for m in r["members"]:
            entry = z.getinfo(m["member"])
            require(
                entry.file_size == m["bytes"] and entry.CRC == int(m["crc32"], 16),
                entry.filename,
            )
            with z.open(entry) as f:
                require(
                    hashlib.file_digest(f, "sha256").hexdigest() == m["sha256"],
                    entry.filename,
                )
    return dict(
        members=23,
        population=r["row_count"],
        sample=q["rows_returned"],
        scope=r["scope"],
        sha256=sha(ZIP),
    )


def evidence_files(sealed):
    files = [
        ROOT / "results/tables" / f
        for f in ("main_results.csv", "hypotheses_outcome.csv")
    ]
    files.extend(
        [
            V3 / "common_v3_loader.py",
            G1 / "recovery.json",
            G1 / "quality/ton_quality.json",
            G1 / "network_only.yaml",
            G1 / "dataset_manifest.json",
            G1 / "feature_mapping_v3.yaml",
        ]
    )
    for path in [
        "gap1/cache",
        "gap1/runs",
        "gap1/tables",
        "gap2/tables",
        "gap3/acceptance_masks",
        "gap3_ext/tables",
        "gap3_ext/acceptance_masks",
    ]:
        files.extend(p for p in (V3 / path).rglob("*") if p.is_file())
    for folder in ("gap1", "gap2", "gap3", "gap3_ext"):
        files.extend((V3 / folder).glob("*.py"))
    for key, m in sealed.items():
        if key in RUNS and key[0] in ("E1", "E3"):
            files.extend(
                ROOT / m["run_directory"] / x for x in m["output_paths"].values()
            )
    files.extend((ROOT / "results/manifests").glob("*.json"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def check_identity(row, tag, src, tgt, seed, threshold):
    require(
        (row["experiment"], row["source"], row["target"], row["seed"])
        == (tag, src, tgt, seed),
        f"Swapped identity {tag} {seed}",
    )
    require(
        np.isclose(row["decision_threshold"], threshold, atol=1e-12, rtol=0),
        f"Threshold {tag} {seed}",
    )


def check_metrics(label, metrics, ref):
    for k, value in metrics.items():
        if k in ref and isinstance(value, (int, float, np.number)):
            require(
                np.isclose(value, ref[k], rtol=0, atol=1e-10, equal_nan=True),
                f"{label}: {k} {value} vs {ref[k]}",
            )


def score(system, split):
    # Forest, calibrator, domain and constraint functions are row-local.
    x = split.raw
    require(
        list(x.columns) == FEATURES_6 and np.isfinite(x.to_numpy()).all(),
        "Changed or nonfinite features",
    )
    require(np.isin(split.y, [0, 1]).all(), "Non-binary labels")
    _, first, inv = np.unique(
        x.to_numpy(), axis=0, return_index=True, return_inverse=True
    )
    d = system.decide(x.iloc[first].reset_index(drop=True))
    return {
        k: d[k][inv.ravel()] for k in ("U", "D", "V", "p", "R", "hard_invalid", "label")
    }


def source_inputs(bundle, src, files):
    if files:
        with np.load(files["evaluation_inputs"]) as z:
            x = pd.DataFrame(z["source"], columns=z["columns"].tolist())
            y = z["source_labels"]
        idx = {part: np.load(files["partition_" + part]) for part in PARTS}
    else:
        key = "unsw_src" if src == "unsw" else src
        x = pd.read_parquet(G1 / f"cache/{key}.parquet")[FEATURES_6]
        y = np.load(G1 / f"cache/{key}_y.npy")
        # Four-way splitting assigns entire exact-feature groups. Recover row
        # positions without relying on a reset DataFrame index as a global ID.
        h = groups(x, False)
        idx = {
            part: np.flatnonzero(np.isin(h, groups(bundle[tag].raw, False)))
            for part, tag in PARTS.items()
            if tag in bundle
        }
        cal = np.setdiff1d(np.arange(len(y)), np.concatenate(list(idx.values())))
        idx["calibration"] = cal
        raw = x.iloc[cal].reset_index(drop=True)
        bundle["s_cal"] = DataSplit(
            "cal",
            "source_calibration",
            bundle["system"].pre.transform(raw),
            y[cal],
            raw,
        )
    require(
        np.array_equal(np.sort(np.concatenate(list(idx.values()))), np.arange(len(y))),
        "Source row overlap or omission",
    )
    h = groups(x, False)
    require(
        sum(len(np.unique(h[i])) for i in idx.values()) == len(np.unique(h)),
        "Source feature group overlap",
    )
    for part, tag in PARTS.items():
        split = bundle[tag]
        require(
            x.iloc[idx[part]].reset_index(drop=True).equals(split.raw)
            and np.array_equal(y[idx[part]], split.y),
            f"Split order {part}",
        )
        require(
            np.array_equal(bundle["system"].pre.transform(split.raw), split.X),
            f"Preprocessor mismatch {part}",
        )
    return x, y, idx


def inventory_run(e, src, tgt, s, bundle, test, manifest, cross, within):
    uid = runid(e, s)
    require(P["directions"][e] == [src, tgt], "Wrong direction " + uid)
    system = bundle["system"]
    threshold = system.cfg.threshold
    require(
        len(system.clf.estimators_) == P["trees"] and system.clf.random_state == s,
        "Forest " + uid,
    )
    if manifest:
        directory = ROOT / manifest["run_directory"]
        files = {k: directory / v for k, v in manifest["output_paths"].items()}
        original = pd.read_csv(files["main_results"]).iloc[0]
        ctrl = pd.read_csv(files["within_results"]).iloc[0]
        require(
            original.model_hash == ctrl.model_hash == bundle["lineage"]["model_hash"]
            and original.run_id == ctrl.run_id,
            uid,
        )
        audit = load(files["leakage_audit"])
        control = "WITHIN_" + e
        model = files["model_rf"]
    else:
        directory = G1 / "runs" / uid
        files = {}
        model = directory / "model/rf.joblib"
        meta = load(directory / "model/metadata.json")
        require(
            (meta["experiment"], meta["source"], meta["target"], meta["seed"])
            == (e, src, tgt, s),
            uid,
        )
        audit = load(directory / "leakage_audit.json")
        metrics = load(directory / "metrics.json")
        original, ctrl = metrics["cross_row"], metrics["within_row"]
        control = "WITHIN_" + src.upper()
    require(
        audit["passed"]
        and not audit["violations"]
        and all(
            a["role"] in ("source_train", "source_calibration", "source_val")
            or a["event"] == "final_evaluation"
            for a in audit["events"]
        ),
        "Leakage " + uid,
    )
    check_identity(original, e, src, tgt, s, threshold)
    check_identity(ctrl, control, src, src, s, threshold)
    check_identity(cross.loc[e, s], e, src, tgt, s, threshold)
    check_identity(within.loc[control, s], control, src, src, s, threshold)
    x, y, idx = source_inputs(bundle, src, files)
    sd = sample_digest(x, y)
    td = sample_digest(test.raw, test.y)
    if manifest:
        _, identity = inspect_split_bundle(
            files["partition_train"].parent,
            e + "_" + src,
            s,
            x,
            y,
            {part: bundle[tag] for part, tag in PARTS.items()},
        )
        require(
            identity["cohort_sha256"] == original.source_cohort_sha256
            and td == original.target_cohort_sha256,
            "Cohort " + uid,
        )
        require(
            sample_digest(bundle["s_fval"].raw, bundle["s_fval"].y)
            == ctrl.target_cohort_sha256,
            "Holdout " + uid,
        )
    if tgt == "ton" or src == "ton":
        ton = test.y if tgt == "ton" else y
        require(len(ton) == 200000 and sum(ton) == 192793, "Unexpected ToN sample")
    splits = []
    data = {}
    diagnostics = []
    for part, pop in [(part, bundle[name]) for part, name in PARTS.items()] + [
        ("target", test)
    ]:
        d = score(system, pop)
        g = groups(pop.raw)
        positions = idx[part] if part != "target" else np.arange(len(pop.y))
        splits.append(
            dict(
                experiment=e,
                seed=s,
                partition=part,
                role=pop.role,
                rows=len(pop.y),
                attacks=int(pop.y.sum()),
                exact_groups=np.unique(groups(pop.raw, False)).size,
                rounded_groups=np.unique(g).size,
                row_hash=digest(positions),
                group_hash=digest(g),
                label_hash=digest(pop.y),
                source_positions_disjoint=True,
                source_exact_groups_disjoint=True,
                index_source="sealed"
                if manifest
                else "reconstructed from source groups"
                if part != "target"
                else "cache",
            )
        )
        if part in ("target", "selection"):
            for k, v in dict(**d, group=g, y=pop.y).items():
                data[part + "_" + k] = v
        for signal in "UDV":
            a = d[signal]
            ok = np.isfinite(a) & ~d["hard_invalid"]
            vals, counts = np.unique(a[ok], return_counts=True)
            diagnostics.append(
                dict(
                    experiment=e,
                    seed=s,
                    partition=part,
                    signal=signal,
                    rows=len(a),
                    hard_invalid=d["hard_invalid"].sum(),
                    missing=(~np.isfinite(a)).sum(),
                    eligible=ok.sum(),
                    unique=len(vals),
                    constant=len(vals) <= 1,
                    zero_frequency=(a[ok] == 0).mean(),
                    variance=np.var(a[ok], dtype=np.float64),
                    tie_frequency=counts[counts > 1].sum() / ok.sum(),
                    frozen_weight=system.cfg.weights["UDV".index(signal)],
                )
            )
        if part in ("target", "final_validation"):
            scores = classification_metrics(pop.y, d["p"], thr=threshold)
            scores.update(
                evaluate_selective(
                    pop.y, d["p"], d["R"], d["hard_invalid"], system.cfg.tau, threshold
                )
            )
            parent, summary = (
                (original, cross.loc[e, s])
                if part == "target"
                else (ctrl, within.loc[control, s])
            )
            check_metrics(uid + " " + part, scores, parent)
            # The V3 merged table omits these fields for its sealed rows.
            if manifest:
                summary = summary.drop(
                    ["fnr", "fpr_all", "n_accepted", "n_inspect"], errors="ignore"
                )
            check_metrics(uid + " summary " + part, scores, summary)
    cache = CACHE / (uid + ".npz")
    np.savez_compressed(cache, **data)
    return (
        dict(
            experiment=e,
            source=src,
            target=tgt,
            seed=s,
            origin="sealed" if manifest else "new snapshot",
            model_path=model.relative_to(ROOT).as_posix(),
            model_sha256=sha(model),
            cache_sha256=sha(cache),
            control_id=control,
            control_path=(
                files["within_results"] if manifest else directory / "metrics.json"
            )
            .relative_to(ROOT)
            .as_posix(),
            source_digest=sd,
            target_digest=td,
            feature_digest=digest(test.raw.to_numpy()),
            source_rows=len(y),
            target_rows=len(test.y),
            trees=len(system.clf.estimators_),
            threshold=threshold,
            tau=system.cfg.tau,
            **dict(zip(("wu", "wd", "wv"), system.cfg.weights)),
            leakage_passed=True,
            within=ctrl["macro_f1"],
            cross=original["macro_f1"],
            accuracy=original["accuracy"],
            fpr=original["fpr"],
            source_role=bundle["s_val"].role,
            features="|".join(FEATURES_6),
        ),
        splits,
        diagnostics,
    )


def run():
    pre = snapshot_protected_files()
    sealed = sealed_runs(ROOT)
    print("Verifying the 23 recovered network files and model inputs", flush=True)
    info = dict(
        protocol=sha(OUT / "protocol.yaml"),
        protected=pre,
        python=platform.python_version(),
        packages={
            k: importlib.metadata.version(k)
            for k in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "joblib",
                "matplotlib",
                "pyarrow",
            )
        },
        plan=P,
        ton=recovery(),
        files=evidence_files(sealed),
        provenance="E1 and E3 verified against sealed outputs. Other hashes are first observed V4 snapshots.",
    )
    save(MAN / "inputs.json", info)
    keys = ["experiment", "seed"]
    cross = complete(pd.read_csv(G1 / "tables/gap1_6dir_results.csv")).set_index(
        keys, drop=False
    )
    within = pd.read_csv(G1 / "tables/gap1_within_results.csv").set_index(
        keys, drop=False, verify_integrity=True
    )
    records = []
    checks = []
    signals = []
    for e, src, tgt, s, bundle, test in iter_all_18_bundles():
        uid = runid(e, s)
        print("Replaying", uid, flush=True)
        try:
            row, splits, diag = inventory_run(
                e,
                src,
                tgt,
                s,
                bundle,
                test,
                sealed[e, s] if e in ("E1", "E3") else None,
                cross,
                within,
            )
        except Exception as error:
            raise RuntimeError(f"{uid} failed verification") from error
        records.append(row)
        checks.extend(splits)
        signals.extend(diag)
        print(uid, "verified", flush=True)
    df = complete(pd.DataFrame(records))
    for col in ("model_sha256", "target_digest", "source_digest"):
        df[col + "_uses"] = df.groupby(col)[col].transform("size")
    require(pre == snapshot_protected_files(), "Protected files changed")
    table("run_inventory", df)
    table("split_checks", checks)
    table("signal_diagnostics", signals)
