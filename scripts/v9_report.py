"""Generate scoped reports from v9 checkpoints. Preserve pre-v9 notebook cells."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.v9_integrity import ROOT, OUT, digest, save
from scripts.v9_evidence import sign_test
from src.proposed.flows import SETTINGS, UNIFORM


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def csv(name):
    return pd.read_csv(OUT / (name + ".csv"))


def write(name, s):
    (OUT / name).write_text(s.strip() + "\n", encoding="utf8")


def semantic(captures):
    import pyarrow.parquet as pq

    validated = []
    for info in captures:
        p = Path(info["features_parquet"])
        cols = pq.ParquetFile(p).schema.names
        data = pd.read_parquet(p)
        eligible = data[UNIFORM]
        valid = np.isfinite(eligible).all(axis=1) & eligible.ge(0).all(axis=1)
        for v in ("bytes", "packets"):
            valid &= data["bidirectional_" + v].eq(
                data["src2dst_" + v] + data["dst2src_" + v]
            )
        if (
            len(data) != info["n_flows"]
            or cols != ["flow_id", "first_seen_ms"] + UNIFORM
            or info["settings"] != SETTINGS
            or info["nfstream_version"] != "6.6.0"
            or not valid.all()
        ):
            raise ValueError("Unverified contract " + info["capture_id"])
        validated.append(
            dict(
                capture_id=info["capture_id"],
                rows=len(data),
                valid=int(valid.sum()),
                feature_sha256=digest(p),
                meta_sha256=digest(Path(info["meta_parquet"])),
                zero_duration=int(data.bidirectional_duration_ms.eq(0).sum()),
                zero_reverse_packets=int(data.dst2src_packets.eq(0).sum()),
                protocol_counts={
                    str(k): int(v) for k, v in data.protocol.value_counts().items()
                },
            )
        )
    return dict(
        contract="F_UNIFORM_V1",
        extracted_columns=37,
        allowed_count=len(UNIFORM),
        allowed=UNIFORM,
        mapping_only=[
            "flow_id",
            "first_seen_ms",
            "label",
            "capture_id",
            "connection",
            "signature",
            "IP addresses",
            "ports",
        ],
        version="6.6.0",
        settings=SETTINGS,
        duration="milliseconds",
        protocol="numeric IP protocol",
        missing="reject nonfinite or negative entries",
        zero="preserve including absent reverse direction",
        validation=validated,
        uniform_all_three=False,
        limitation="ToN-IoT absent. UNSW partial. Semantics checked via shared extractor and recorded settings.",
    )


def notebook(report):
    import nbformat as nb
    import io, base64
    from matplotlib.figure import Figure
    from sklearn.metrics import roc_curve

    path = ROOT / "notebooks/OUTPUT.ipynb"
    original = OUT / "OUTPUT_before_v9.ipynb"
    if not original.exists():
        original.write_bytes(path.read_bytes())
    book = nb.read(path, as_version=4)
    old = [c for c in book.cells if not c.metadata.get("qacs_v9")]
    cells = []

    def section(s):
        cells.append(nb.v4.new_markdown_cell(s, metadata={"qacs_v9": True}))

    section(report)
    for title, name, cols in [
        ("Completion by registered scope", "FINAL_GAP_COMPLETION_MATRIX", None),
        ("Capture and archive inventory", "dataset_inventory", None),
        ("CIC mapping", "cic_mapping", None),
        ("UNSW candidate alignment", "unsw_mapping", None),
        (
            "CSV transfer by direction and seed",
            "table_transfer",
            [
                "experiment",
                "seed",
                "source_fpr_cap",
                "balanced_accuracy",
                "attack_recall",
                "fpr",
                "roc_auc",
                "gate_pass",
            ],
        ),
        ("CIC source feasibility by model and seed", "source_models", None),
        ("CIC development confusion counts and operating points", "development", None),
        (
            "UNSW temporal development with frozen source thresholds",
            "unsw_classifier",
            None,
        ),
        ("UNSW temporal risk by seed and capture", "unsw_risk", None),
        ("UNSW temporal selection", "unsw_selective", None),
        ("UNSW temporal paired clock sensitivity", "unsw_noise_intervals", None),
        ("UNSW temporal explanations", "unsw_shap", None),
        ("Three-signal ablations on CIC", "ABLATION_STUDY_RESULTS", None),
        ("CIC source-frozen selection", "policy", None),
        ("SHAP signed deletion with group bootstrap bounds", "shap_replay", None),
        ("CIC explanation timing and sensitivity", "tree_checks", None),
    ]:
        t = csv(name)
        if cols:
            t = t[cols]
        section(
            "### "
            + title
            + "\n\n"
            + t.to_html(
                index=False,
                float_format=lambda v: format(v, ".5g"),
                na_rep="—",
                border=0,
            )
        )
    fig = Figure(figsize=(10, 4.1), layout="constrained")
    left, right = fig.subplots(1, 2)
    for seed in (11, 22, 42):
        d = pd.read_parquet(OUT / f"friday_{seed}.parquet")
        fpr, tpr, _ = roc_curve(d.y, d.p)
        left.plot(fpr, tpr, label=str(seed))
        e = ((d.p >= 0.5) != d.y).to_numpy()
        _, ix, n = np.unique(d.risk, return_inverse=True, return_counts=True)
        cum = np.cumsum(n)
        right.step(
            cum / len(e),
            np.cumsum(np.bincount(ix, weights=e)) / cum,
            where="post",
            label=str(seed),
        )
    left.plot([0, 1], [0, 1], ls="--", color="gray")
    left.set(xlabel="False-positive rate", ylabel="Recall", title="Friday ROC")
    right.set(
        xlabel="Coverage", ylabel="Error rate", title="Friday risk by accepted fraction"
    )
    for ax in (left, right):
        ax.legend(title="Seed")
        ax.grid(alpha=0.18)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    (OUT / "development_curves.png").write_bytes(buf.getvalue())
    section(
        "### Historical Friday development sample\n\nThe risk curve uses the fixed 0.5 classifier and the source-selected risk head. Steps include all equal-risk flows together.\n\n![ROC and risk curves](attachment:curves.png)"
    )
    cells[-1].attachments = {
        "curves.png": {"image/png": base64.b64encode(buf.getvalue()).decode()}
    }
    fig = Figure(figsize=(10, 4.3), layout="constrained")
    ax, risk_ax = fig.subplots(1, 2)
    for cap, color in [(15, "#137c71"), (16, "#7042a4")]:
        for seed, ls in [(11, "-"), (22, "--"), (42, ":")]:
            d = pd.read_parquet(OUT / f"unsw_dev_{cap}_{seed}.parquet")
            label = f"{cap}.pcap / {seed}"
            a, b, _ = roc_curve(d.y, d.p)
            ax.plot(a, b, color=color, ls=ls, label=label)
            fixed = read(f"unsw_freeze_{seed}.json")
            e = ((d.p >= 0.5) != d.y).to_numpy()
            _, ix, n = np.unique(
                d[fixed["chosen"]], return_inverse=True, return_counts=True
            )
            cum = np.cumsum(n)
            risk_ax.step(
                cum / len(e),
                np.cumsum(np.bincount(ix, weights=e)) / cum,
                color=color,
                ls=ls,
                where="post",
            )
    ax.set(
        xlim=(0, 0.05),
        ylim=(0, 1.03),
        title="UNSW ROC near the operating point",
        xlabel="False-positive rate",
        ylabel="Recall",
    )
    risk_ax.set(title="UNSW selective risk", xlabel="Coverage", ylabel="Error rate")
    ax.legend(loc="lower right", fontsize=8)
    for a in (ax, risk_ax):
        a.grid(alpha=0.18)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=135)
    (OUT / "unsw_curves.png").write_bytes(buf.getvalue())
    section(
        "### UNSW temporal development\n\nThe ROC panel shows FPR up to 5%. The risk curves use the source-selected fallback with a fixed 0.5 classifier. Both panels use the same colors and line styles.\n\n![UNSW ROC and risk curves](attachment:unsw.png)"
    )
    cells[-1].attachments = {
        "unsw.png": {"image/png": base64.b64encode(buf.getvalue()).decode()}
    }
    section(
        "### Earlier notebook material\n\nThe following cells are historical. Their conclusions retain their original scope."
    )
    book.cells = cells + old
    nb.validate(book)
    nb.write(book, OUT / "OUTPUT.ipynb")
    path.write_bytes((OUT / "OUTPUT.ipynb").read_bytes())


def build():
    failures = read("failures.json") if (OUT / "failures.json").exists() else {}
    if any(
        k not in ("pytest", "historical_notebooks", "holm_sensitivity")
        for k in failures
    ):
        write("REMAINING_BLOCKERS.md", "# Incomplete v9 execution\n\n" + str(failures))
        raise RuntimeError(
            "Prior phase failed. See failures.json before publishing gates."
        )
    history = read("history.json")
    results = read("replay_gates.json")
    ranking = results["ranking"]
    audits = csv("row_audit")
    ground = read("GROUND_TRUTH_MAPPING_AUDIT.json")
    cic = pd.DataFrame(ground).T.drop(columns=["by_protocol", "offset_hours_rounded"])
    cic.rename_axis("day").to_csv(OUT / "cic_mapping.csv")
    unsw = pd.DataFrame(read("unsw_alignment.json")).T
    unsw.index = [s.split("/")[-1] for s in unsw.index]
    unsw.rename_axis("capture").to_csv(OUT / "unsw_mapping.csv")
    archives = read("DATASET_INTEGRITY_REPORT.json")
    caps = read("cic_captures.json")
    recovered = [
        json.loads(p.read_text()) for p in sorted((OUT / "unsw").glob("*manifest.json"))
    ]
    if len(recovered) != len(unsw) or len(cic) != 5:
        raise ValueError("Incomplete alignment")
    for item in recovered:
        (member,) = [
            m
            for m in archives["UNSW-NB15.zip"]["local"]
            if m["sha256"] == item["pcap_sha256"] and m["verified"]
        ]
        item.update(member=member, verified=True)
    save("CAPTURE_MANIFEST.json", caps + recovered)
    features = semantic(caps + recovered)
    save("FEATURE_COMPATIBILITY_REPORT.json", features)
    inventory = []
    for name, record in archives.items():
        records = record.get("local", [])
        inventory.append(
            dict(
                file=name,
                bytes=record.get("bytes"),
                central_directory=record.get("central_directory"),
                verified_members=sum(r["verified"] for r in records)
                if records
                else (
                    len(record.get("members", []))
                    if record.get("first_bad_crc") is None
                    else 0
                ),
                truncated_member=records[-1]["member"].split("/")[-1]
                if records and not records[-1]["verified"]
                else "",
            )
        )
    for m in caps:
        inventory.append(
            dict(
                file=Path(m["source_path"]).name,
                bytes=m["bytes"],
                verified_members=int(m["verified"]),
            )
        )
    pd.DataFrame(inventory).fillna("").to_csv(
        OUT / "dataset_inventory.csv", index=False
    )
    gates = history + [features]
    for idx, name in enumerate(
        ["classifier", "risk", "selective", "noise_intervals", "shap", "shap"]
    ):
        gates[idx]["unsw_temporal_development_only"] = json.loads(
            csv("unsw_" + name).to_json(orient="records")
        )
    gates[6]["unsw_temporal_split"] = read("unsw_split.json")
    gates[1].update(
        historical_prediction_replay=results["historical"], pairwise_trial=ranking
    )
    gates[2].update(
        historical_prediction_replay=results["selective"],
        joint_pass_before_ci=results["actual_joint_pass"],
    )
    gates[4].update(signed_replayed=int(csv("shap_replay").signed.ge(0.05).sum()))
    gates[6].update(
        missing_target_hash=int(audits.target_hash.isna().sum()),
        distinct_group_sequences=int(audits.target_group_sequence_sha256.nunique()),
        overlapping_group_runs=int(
            audits.selection_target_group_intersection.gt(0).sum()
        ),
        development_partitions=read("development_split.json"),
    )
    certificates = read("row_oracles.json")
    save(
        "INFEASIBILITY_CERTIFICATES.json",
        dict(
            csv_raw_predictions=certificates,
            csv_counts=read("csv_oracles.json"),
            friday_diagnostic=read("development_oracles.json"),
        ),
    )
    status = [
        (
            "Cross-benchmark generalization",
            "FAILED",
            f"{gates[0]['csv_pass']}/{gates[0]['csv_checks']} CSV checks. Uniform E1–E6 blocked.",
        ),
        (
            "Three-signal risk",
            "FAILED",
            f"Pairwise CSV gain {ranking['improvement_fraction']:.2%}. Required lower bound 10%.",
        ),
        (
            "Selective prediction",
            "FAILED",
            f"{results['actual_joint_pass']}/36 historical joint operating checks before the recall CI. Four oracle failures.",
        ),
        (
            "Measurement robustness",
            "PARTIALLY FILLED",
            "Historical CSV passes. Full uniform regression unavailable.",
        ),
        (
            "SHAP reliability",
            "PARTIALLY FILLED",
            f"{gates[4]['signed_replayed']}/18 signed separation passes. Cohorts kept separate.",
        ),
        (
            "Explanation cost",
            "PARTIALLY FILLED",
            "Historical savings reproduced from tables. Full uniform timing and fidelity unavailable.",
        ),
        (
            "Leakage safeguards",
            "PARTIALLY FILLED",
            f"{gates[6]['missing_target_hash']}/18 target hashes absent from row_audit.csv. Retrospective audit; no untouched confirmation.",
        ),
        (
            "Semantic compatibility",
            "PARTIALLY FILLED",
            f"Five CIC captures and {len(unsw)} UNSW captures checked. No ToN-IoT PCAP.",
        ),
    ]
    matrix = []
    for i, ((area, state, why), g) in enumerate(zip(status, gates), 1):
        row = dict(gap=i, area=area, status=state, evidence=why)
        matrix.append(row)
        suffix = {7: "LEAKAGE_AUDIT", 8: "SEMANTIC_AUDIT"}.get(i, "REGISTERED_GATE")
        save(
            f"GAP{i}_{suffix}.json",
            dict(**row, uniform_six_direction="BLOCKED", results=g),
        )
    from src.evaluation.phase_gates import apply_phase_46

    apply_phase_46(pd.DataFrame(matrix)).to_csv(OUT / "FINAL_GAP_COMPLETION_MATRIX.csv", index=False)
    tables = [pd.read_csv(p) for p in sorted(OUT.glob("table_*.csv"))]
    for name in [
        "development",
        "ABLATION_STUDY_RESULTS",
        "clock_noise",
        "policy",
        "tree_checks",
        "risk_replay",
        "selection_replay",
        "ranking_trial",
        "shap_replay",
        "row_audit",
        "source_models",
        "unsw_classifier",
        "unsw_risk",
        "unsw_selective",
        "unsw_noise",
        "unsw_noise_intervals",
        "unsw_shap",
    ]:
        if (OUT / (name + ".csv")).exists():
            tables.append(csv(name).assign(scope=name))
    pd.concat(tables, ignore_index=True).to_csv(
        OUT / "ALL_EXPERIMENTAL_RESULTS.csv", index=False
    )
    report = documents(cic, unsw, gates, results, certificates)
    notebook(report)
    manifest = dict(
        seeds=[11, 22, 42],
        confirmatory=False,
        tests=read("TEST_REPORT.json"),
        scripts={p.name: digest(p) for p in (ROOT / "scripts").glob("*v9*.py")},
        config_sha256=digest(ROOT / "configs/remaining_gaps.yaml"),
        outputs={
            p.relative_to(OUT).as_posix(): digest(p)
            for p in sorted(OUT.rglob("*"))
            if p.is_file()
            and p.name != "EXPERIMENT_MANIFEST.json"
            and not p.name.endswith(".tmp")
        },
    )
    save("EXPERIMENT_MANIFEST.json", manifest)


def documents(cic, unsw, g, results, certs):
    q = results["ranking"]
    gains = list(q["direction_improvements"].values())
    p = [sign_test(gains, cut) for cut in [0, 0.1]]
    adj = [min(1, max(min(p) * 2, v)) for v in p]
    tree = csv("tree_checks")
    noise = csv("clock_noise")
    scores = csv("development")
    passes = csv("policy").source_feasible.eq(True).sum()
    replay = csv("prediction_replay")
    mismatches = replay.difference.abs()
    source = csv("source_models").dropna(subset=["possible"])
    frontier = source.groupby("model").possible.sum().sort_values(ascending=False)
    trial = csv("unsw_classifier").drop_duplicates(["seed", "capture", "threshold"])
    selective = csv("unsw_selective")
    urisk = csv("unsw_risk").groupby("method").aurc.mean()
    uex = csv("unsw_shap")
    noise_ci = csv("unsw_noise_intervals")
    summary = read("TEST_REPORT.json")
    supplement = []
    if (OUT / "release_replay/verification.json").is_file():
        releases = read("release_replay/verification.json")
        success = [
            version
            for version, row in releases["release_tests"].items()
            if row["exit_code"] == 0
        ]
        supplement.append(
            f"Independent replay using the notebook exports from Git revision {releases['revision'][:7]} passed for releases {', '.join(success)} in scratch copies. V8 exports matched the archived checksums. The original release paths in the workspace remain absent."
        )
    if (OUT / "historical_holm_sensitivity.csv").is_file():
        ties = csv("historical_holm_sensitivity")
        supplement.append(
            f"The historical Holm sensitivity table checked {int(ties.degenerate_all_ties.sum())} missing test values against their matched rows. All outcomes within each matched row were tied. For this sensitivity analysis only, those comparisons use the degenerate null convention of a zero statistic and p equal to one. Holm adjustment was recomputed across {len(ties)} comparisons. This leaves the archived table unchanged."
        )
    stats = f"""## Statistical validation

The registered evaluator used the strongest single signal within each run. Lower AURC is better. Direction-clustered intervals are based on six directions. Repeated targets limit independence. Three seeds on Friday do not supply three separate capture groups.

| CSV analysis | Mean paired gain | 95% lower bound |
|---|---:|---:|
| Remaining-gaps tables | {g[1]['csv']['improvement_fraction']:.2%} | {g[1]['csv']['paired_improvement_ci95_lower']:.2%} |
| Frozen proposed replay | {results['historical']['improvement_fraction']:.2%} | {results['historical']['paired_improvement_ci95_lower']:.2%} |
| Pairwise ranking trial | {q['improvement_fraction']:.2%} | {q['paired_improvement_ci95_lower']:.2%} |

For the ranking trial, one-sided sign flips over all 64 direction sign assignments gave p values {p[0]:.4f} and {p[1]:.4f} at zero and 10% gain. Holm correction within this two-test family gave {adj[0]:.4f} and {adj[1]:.4f}. These exploratory tests assume symmetric independent direction effects. They do not adjust for earlier architecture searches.

The historical selective replay had accepted-recall gain lower bounds of {results['selective']['accepted_recall_gain_ci95_lower'][0]:.4f} and {results['selective']['accepted_recall_gain_ci95_lower'][1]:.4f} at the 80% and 95% gates. Both miss zero. Observed coverage was checked separately because the registered function groups by nominal coverage.

The original signed SHAP separation passed in {g[4]['signed_replayed']}/18 runs. Only {csv('shap_replay').lo.ge(.05).sum()} lower bounds reached 0.05 in the additional 1,000-resample feature-group bootstrap. This interval is descriptive. The historical data do not supply independent capture identifiers for this cohort."""
    write("STATISTICAL_VALIDATION_REPORT.md", stats)
    root = f"""## Why the gaps remain open

1. The CSV transfer checks failed. In CIC development, Thursday calibration retained only ten attacks after filtering. The calibrated baseline had zero Friday recall for seed 22. Class-balanced ExtraTrees with three directional ratios produced Friday balanced accuracies between {scores.loc[(scores.model=='multiview') & scores.day.str.startswith('Friday'),'ba'].min():.2%} and {scores.loc[(scores.model=='multiview') & scores.day.str.startswith('Friday'),'ba'].max():.2%}. The same held-out day was already studied, and removal of overlapping signatures changes the population.
2. The historical CIC aggregate gain was {g[1]['cic_gain']:.2%}. Fusion lost against the best signal on each separate day. Nested source group splits compared three single signals with pairwise logistic ranking on frozen classifier errors. The ranking trial reduced mean fusion AURC from {results['historical']['fusion_aurc']:.4f} to {q['fusion_aurc']:.4f}. The matched single-signal control still achieved {q['control_aurc']:.4f}. The separate adaptive fallback is logged in row_audit.csv. The base classifier was frozen before these folds.
3. An oracle can reject at most the coverage budget. Even spending the entire budget on false positives leaves {sum(not c['oracle_feasible'] for c in certs)} of 36 CSV cases infeasible. These need classifier changes. The new CIC uncertainty thresholds met the source constraints in {passes}/6 cases. Infeasible source policies were withheld.
4. The original small-noise CSV gate passed. Track B E5 seed 42 separately lost 6.82 percentage points of recall. The new CIC diagnostic perturbed within-flow time measurements together by up to 1%. Its maximum recall loss was {noise.loc[noise.protocol=='all','recall_loss'].max():.2%}. A single Friday capture cannot support capture-level uncertainty estimates.
5. The signed fidelity difference is small or negative in most original runs. The separate valid-adversarial table reports {g[4]['separate_500_cohort']['pairs']:,} pairs with {g[4]['separate_500_cohort']['missing_separation']} unidentifiable separations. Pair counts alone cannot prove uniqueness. The replayed mixed cohort has 500 distinct row IDs per run. Its errors and deletion probabilities were checked against frozen labels and predictions. The observed base-value dispersion in shap_replay.csv is a consistency check. It does not independently recover the expected value.
6. Historical savings average {g[5]['cic_reported_mean_percent']:.2f}% for CIC and {g[5]['track_b_percent']:.2f}% for Track B. The latter was recalculated from times. CIC values were averaged from recorded percentages. In the new Friday checks the trigger ran on {int(tree.triggered.sum())} of {int(tree.n.sum())} rows. Selected and full TreeSHAP agreed on those rows. The omitted rows have no measured fidelity guarantee. Each timing is a single warmed run and memory covers Python allocations only. Interventional sensitivity used 32 examples per seed with backgrounds of 16 and 64. The small incorrect cohorts of {tree.incorrect.tolist()} cannot support a reliable new separation claim.
7. Historical flags reported zero failures. Of 18 replays, {g[6]['missing_target_hash']} lack target cohort hashes. There are {g[6]['distinct_group_sequences']} distinct ordered target group sequences. Shared group values occur in {g[6]['overlapping_group_runs']} selection–target comparisons. Identical feature groups alone cannot establish reuse of an individual flow. Confirmation requires independent captures.
8. NFStream 6.6.0 was used for both available families. Only 35 of 37 extracted columns are predictive. The partial UNSW coverage and missing ToN-IoT PCAPs prevent full semantic validation."""
    write("ROOT_CAUSE_ANALYSIS.md", root)
    blocks = """## Remaining blockers

The [UNSW-NB15 source page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) identifies the PCAP collection and event files. The local archive ends inside 17.pcap, 19,134,708 payload bytes short. The eight verified captures can be retained. Individual original missing captures with verified provenance would suffice. A full replacement is optional. The roughly 100 GB collection exceeds available space.

The [ToN-IoT source page](https://research.unsw.edu.au/projects/toniot-datasets) describes raw network PCAPs and SecurityEvents_GroundTruth_datasets. The local TON-IOT.zip ends inside a Linux process log. Its verified prefix includes no PCAP. The processed network ZIP passes CRC checks and contains CSV files. Both university URLs redirected to a page returning HTTP 503 during local retrieval. No verified alternative supplied individual captures within the authorized download limits. No large files were downloaded.

A complete three-family extraction, verified time alignment, independent cohorts and full E1–E6 regressions remain outstanding. This execution covers a subset of the proposed architectures. It does not implement the full requested JCRS-V2 suite, all adaptation methods, complete specialist verification, or deployment caching. The inventory records files and selected hashes. It is not a manual review or independent reconstruction of every historical checkpoint and notebook."""
    write("REMAINING_BLOCKERS.md", blocks)
    body = f"""# QACS-IDS v9 scientific review

**No gap is verified as fully filled at the requested scope.** The registered CSV tests and the uniform PCAP work have different populations. E1–E6 uniform evaluation remains blocked. See FINAL_GAP_COMPLETION_MATRIX.csv for the scope of each finding.

## Dataset evidence

All five CIC hashes matched. Of {cic.extracted.sum():,} flows, the replay reproduced {cic.replayed.sum():,} stored feature rows and labels exactly, including {cic.attack.sum():,} attacks and {cic.benign.sum():,} benign examples. The bidirectional daily annotation rule excluded {cic.conflicts.sum():,} conflicting flows and {cic.absent.sum():,} unmatched flows. Only {cic.unique_one_to_one.sum():,} matched tuples were one-to-one. Agreement with the original rule does not establish per-event correctness.

Observed timestamp differences clustered around 3 and 15 hours, consistent with an ambiguous 12-hour clock. The review retained the calendar date, subtracted three hours from capture time, folded the hour modulo 12, and required unique tuple-minute matches with duration differences at most 1 ms. This produced {cic.conflict_review_only.sum():,} review candidates. None were admitted to training. On Wednesday, excluded flows had median 14 packets versus 6 for retained flows. Friday medians were 14 versus 4. This is evidence of selection differences. Timeout effects were not separately identified.

The {len(unsw)} recovered UNSW captures yielded {unsw.flows.sum():,} flows. Each passed member length, CRC, SHA-256 reread and packet boundary checks. These establish local integrity only. Matching required TCP or UDP, a unique bidirectional tuple with exact start and end seconds in the released labelled flow files, and consistency with exact event records. Of {unsw.candidate_labels.sum():,} candidate labels, {unsw.attack.sum():,} were attacks. The remaining {unsw.excluded.sum():,} flows were excluded. The fragments include adjacent capture boundaries and cannot be assumed independent.

## Reproducibility and scope

Seeds 11, 22 and 42 were used. CIC development drew up to 18,000 rows per day with sampling seed 42, removed connection and predictor signatures previously seen on earlier days, trained on Monday through Wednesday, calibrated on Thursday and evaluated on historical Friday. The risk ablation uses a fixed 0.5 operating point separate from the source-optimized classifier threshold.

The proposed CSV replay checked 18 runs and 144 risk rows. The foundation cache reproduced {int(mismatches.le(1e-10).sum())}/{len(mismatches)} AURCs with the seeded random tie ordering in its original evaluation code. Using stable sorting instead changed AURC by up to {replay.stable_difference.abs().max():.6f}. The two conventions are recorded in prediction_replay.csv.

## Source model experiments

Tuesday and Wednesday alternated as held source days. Training used Monday and the remaining day. This is a separability diagnostic that uses the held source labels to bound the best feasible threshold. It does not select an operating point for deployment. Counts out of six source-day and seed combinations were {', '.join(str(k)+' '+str(int(v)) for k,v in frontier.items())}. The denoising autoencoder reached its iteration limit before convergence. The contrastive and benign covariance-alignment models showed poor transfer. No model was promoted on these diagnostics.

## Recovered UNSW temporal study

Four captures supported classifier fitting and two expanding-window error folds. Capture 13 calibrated probabilities, 14 fixed policies, and 15 and 16 supplied {int(trial.groupby('capture').n.first().sum()):,} development rows. We removed 120 seconds at both ends of each capture and excluded connections and exact predictor signatures seen in earlier captures. Adjacent traces on one date share a network environment. These estimates apply only to retained rows and do not count toward E1–E6.

Both source caps selected the same cutoff for each seed. Across {len(trial)} distinct capture and seed results, {int(trial.gate.sum())} met the numerical classifier criteria. Balanced accuracy ranged from {trial.ba.min():.2%} to {trial.ba.max():.2%}, recall from {trial.recall.min():.2%} to {trial.recall.max():.2%}, and FPR from {trial.fpr.min():.2%} to {trial.fpr.max():.2%}. Testing with the default 0.5 classifier gave mean AURC {urisk['U']:.6f} for entropy, {urisk['ranking']:.6f} for ranking and {urisk['dro']:.6f} for GroupDRO. The distance signal used 3 and 15 neighbors and the consistency signal used protocol-specific benign PCA. Conditional error heads are separate extensions.

Mondrian singleton selection and conditional Pareto selection met coverage, FPR and zero recall loss together in {int(selective.joint_pass.sum())}/{len(selective)} development checks. No conformal guarantee is asserted under drift. The paired clock trial had an upper capture-resampling bound of {noise_ci.upper.max():.2%} across metrics and thresholds. The two-capture resampling distribution has only four ordered draws. It cannot establish robust confidence bounds.

TreeSHAP diagnostics sampled 250 rows per held capture per seed. The maximum additivity RMSE was {uex.rmse.max():.3g}. The largest mean cosine after label randomization was {uex.randomization_cosine.max():.3f}. The source-calibrated trigger explained {int(uex.triggered.sum())}/{int(uex.n.sum())} sampled rows. Maximum absolute attribution discrepancy for those selected was {uex.max_difference.max():.3g}. Mean time savings of {uex.saving_fraction.mean():.2%} missed 10%. This single-run comparison excludes trigger construction and includes batch deduplication in the selective timing. Deletion uses the training mean at the three highest absolute attribution coordinates. Only {', '.join(map(str,uex.incorrect))} predictions were incorrect in the respective samples. Runs with fewer than 20 observations in either correctness group were marked undefined. These diagnostics are separate from the original SHAP cohort.

## Test evidence

The current suite returned {summary['suites']['current']['summary'][0]}. The historical suites returned {' / '.join(v['summary'][0] for k,v in summary['suites'].items() if k!='current')}. The seven archived failures cover missing Holm values, historical inventory and digest drift, and unavailable V7 and V8 notebook paths. The original locks and p-values were preserved. See TEST_REPORT.json and pytest.log.

{' '.join(supplement)}

{root}

{stats}

{blocks}"""
    write("FINAL_SCIENTIFIC_REPORT.md", body)
    return body
