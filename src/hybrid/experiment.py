"""Stage one. Fit each source once per seed and each adaptation once per direction."""
from collections import defaultdict
import json
from time import perf_counter
from functools import lru_cache
import joblib
import numpy as np
import pandas as pd
from . import adaptation
from .data import SPEC, PAIRS, load, labels, digest, split, ROOT
from .models import screen
from .training import train_models
from src.features.scale_free_features import CONTRACT


def code_hashes():
    paths = [
        ROOT / "src/hybrid" / name
        for name in (
            "training.py",
            "adaptation.py",
            "experiment.py",
            "models.py",
            "data.py",
        )
    ] + [
        ROOT / "src/features/scale_free_features.py",
        ROOT / "configs/hybrid/cohorts.json",
        ROOT / "configs/remaining_gaps.yaml",
        ROOT / "scripts/run_hybrid_pipeline.py",
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def run(out, protocols, seeds, limit, extended=False, feasibility=False, audit=False):
    reports = out / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    manifest = dict(
        contract=CONTRACT,
        inputs=SPEC,
        code=code_hashes(),
        seeds=seeds,
        protocols=protocols,
        row_limit_per_partition=limit,
        extended=extended,
        feasibility=feasibility,
        audit=audit,
        exploratory=True,
        bundles=[],
        complete=False,
    )

    def checkpoint():
        for name, values in tables.items():
            pd.DataFrame(values).to_csv(reports / (name + ".csv"), index=False)
        (reports / "EXPERIMENT_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2)
        )

    @lru_cache(None)
    def cohort(role):
        d = load(role)
        tables["FEATURE_SEMANTIC_AUDIT"].append(d.audit)
        return d

    @lru_cache(None)
    def partitions(role, seed, source):
        d = cohort(role)
        parts = split(d.groups, seed, source)
        if limit:
            parts = tuple(
                i[adaptation.subset(len(i), limit, seed + j)]
                for j, i in enumerate(parts)
            )
        for j, i in enumerate(parts):
            tables["PARTITIONS"].append(
                dict(
                    role=role,
                    seed=seed,
                    source=source,
                    part=j,
                    rows=len(i),
                    groups=len(np.unique(d.groups[i])),
                )
            )
        return parts

    if audit:
        for role in SPEC:
            cohort(role)
    else:
        for seed in seeds:
            for source in ("cic", "unsw_src", "ton"):
                d = cohort(source)
                i, c, v, f = partitions(source, seed, True)
                train = d.raw[i], labels(source, d, i), d.groups[i]
                cal = d.raw[c], labels(source, d, c)
                val = d.raw[v], labels(source, d, v)
                identity = dict(source=source, seed=seed)
                print("Screening", identity, flush=True)
                kind, anchor, features, anchors = screen(*train, seed, extended)

                def record(name, rows, context):
                    tables[name].extend(dict(**context, **row) for row in rows)

                record("FEATURE_ABLATION_RESULTS", features, identity)
                record("BENIGN_ANCHOR_COMPARISON", anchors, identity)
                config = None
                if set(protocols) - {"S"}:
                    config, search = adaptation.search(*train, seed)
                    record("PSEUDO_DOMAIN_CV", search, identity)
                experiments = [e for e, p in PAIRS.items() if p[0] == source]
                tasks = (["S"] if "S" in protocols else []) + (
                    experiments if config and not feasibility else []
                )
                for key in tasks:
                    target = None
                    adapt = test = np.array([], int)
                    unlabeled = None
                    if key != "S":
                        target = PAIRS[key][1]
                        adapt, test = partitions(target, seed, False)
                        unlabeled = cohort(target).raw[adapt]
                    tag = f"{source}_{seed}_{key}"
                    print("Fitting", tag, kind, anchor, flush=True)
                    ctx = dict(**identity, bundle=tag, model=kind, anchor=anchor)
                    start = perf_counter()
                    frozen, points, calibration, oof, validation = train_models(
                        train, cal, val, (kind, anchor, seed), unlabeled, config
                    )
                    elapsed = perf_counter() - start
                    record("THRESHOLD_FEASIBILITY", points, ctx)
                    record("CALIBRATION", calibration, ctx)
                    if target:
                        m = frozen.adaptation
                        record(
                            "OPTIMAL_TRANSPORT_DIAGNOSTICS",
                            adaptation.diagnostics(train[0], unlabeled, m),
                            ctx,
                        )
                        record(
                            "NULLSPACE_PROJECTION_AUDIT",
                            [dict(**vars(config), **m.diagnostics)],
                            ctx,
                        )
                    bundle = out / (tag + ".joblib")
                    joblib.dump(frozen, bundle, compress=2)
                    arrays = out / (tag + ".npz")
                    np.savez_compressed(
                        arrays,
                        train=i,
                        cal=c,
                        val=v,
                        fval=f,
                        adapt=adapt,
                        test=test,
                        oof=oof[0],
                        risk_oof=oof[1],
                        validation=validation[0],
                        risk_val=validation[1],
                    )
                    manifest["bundles"].append(
                        dict(
                            **ctx,
                            seconds=elapsed,
                            size=bundle.stat().st_size,
                            model_hash=digest(bundle),
                            partition_hash=digest(arrays),
                            target=target,
                            experiments=experiments if key == "S" else [key],
                        )
                    )
                    checkpoint()
    manifest["complete"] = True
    checkpoint()
    (reports / "GAP8_FEATURE_CONTRACT.json").write_text(
        json.dumps(
            dict(
                contract=CONTRACT,
                primitive=["fwd_packets", "bwd_packets", "aligned_protocol"],
                excluded=["bytes", "mean_packet_size"],
                verified=False,
                reason="Exploratory aligned protocol and incomplete session metadata",
            ),
            indent=2,
        )
    )
    return manifest
