"""Verify the replay and issue a versioned endpoint register."""
from common import (
    P,
    OUT,
    MAN,
    ROOT,
    FIG,
    TABLES,
    MASKS,
    G1,
    V3,
    KEY,
    complete,
    read,
    table,
    sha,
    save,
    load,
    compare,
    require,
    cached,
    runid,
    yaml,
)
from common_v3_loader import snapshot_protected_files
from inventory import evidence_files, ZIP
from src.evaluation.replay import sealed_runs
from gap1_transfer import validate_binding
from gap3_selection import VERIFY_FIELDS, pair_rf
from inference import directional, holm
from feasibility import simulate
import numpy as np
import pandas as pd


def register():
    defs = yaml.safe_load((ROOT / "docs/hypotheses.yaml").read_text(encoding="utf8"))
    rows = []
    for h, name in (
        ("H1", "h1_tests"),
        ("H2", "h2_primary_12"),
        ("H3", "h3_primary_6"),
    ):
        data = read(name)
        require(len(data) == P[h]["family"], h)
        np.testing.assert_allclose(holm(data, len(data)).p_holm, data.p_holm)
        for r in data.itertuples():
            endpoint = getattr(
                r, "endpoint", "macro_f1" if h == "H1" else "selective_risk"
            )
            cond = h == "H3"
            rows.append(
                dict(
                    version=P["version"],
                    hypothesis=h,
                    claim=defs[h]["claim"],
                    endpoint=endpoint,
                    level=getattr(r, "level", 100),
                    comparison=getattr(
                        r, "candidate", "cross" if h == "H1" else "qacs_original"
                    ),
                    comparator=getattr(
                        r,
                        "baseline",
                        "same-model source holdout" if h == "H1" else "ungated RF",
                    ),
                    denominator={
                        "macro_f1": "both classes on each full split",
                        "selective_risk": "automated rows",
                        "fpr_accepted": "automated benign rows",
                    }[endpoint],
                    registered_test=defs[h]["test"],
                    actual_test="exact signed ranks " + r.tail,
                    family_size=P[h]["family"],
                    direction_pairs=r.n_complete,
                    nonzero=r.n_nonzero,
                    sign=P[h]["effect"],
                    effect=r.mean_effect,
                    median=r.median_effect,
                    interval_scope="conditional feature-group bootstrap"
                    if cond
                    else "descriptive direction bootstrap",
                    lo=r.conditional_lo if cond else r.direction_lo,
                    hi=r.conditional_hi if cond else r.direction_hi,
                    p_raw=r.p_raw,
                    p_holm=r.p_holm,
                    decision="unavailable"
                    if r.status != "measured"
                    else "criterion met"
                    if r.significant_0_05
                    else "criterion unmet",
                    limitation={
                        "H1": "Shared datasets",
                        "H2": "V tied and six directions underpowered",
                        "H3": "12 constant historical rankings and six directions underpowered",
                    }[h],
                    evidence="tables/" + name + ".csv",
                )
            )
    return table("outcomes_v4", rows)


def run():
    inputs = load(MAN / "inputs.json")
    require(
        snapshot_protected_files() == inputs["protected"], "Protected files changed"
    )
    require(
        evidence_files(sealed_runs(ROOT)) == inputs["files"],
        "A model, archive table, mask or input changed",
    )
    require(sha(ZIP) == inputs["ton"]["sha256"], "ToN archive changed")
    inv = complete(read("run_inventory"))
    pairs = complete(read("h1_pairs"))
    df = read("coverage_replay")
    compare(
        df,
        V3 / "gap3_ext/tables/coverage_6dir.csv",
        KEY + ["method", "protocol", "level"],
        VERIFY_FIELDS,
    )
    compare(
        read("ablation_replay"),
        V3 / "gap2/tables/ablation_6dir.csv",
        KEY + ["ablation", "mode", "target_coverage"],
        ["coverage", "selective_risk", "attack_recall_accepted", "fpr_accepted"],
    )
    require(
        len(read("split_checks")) == 90 and len(read("signal_diagnostics")) == 270,
        "Source inventory",
    )
    require(
        len(df) == 594
        and len(read("h2_secondary")) == 28
        and len(read("h3_secondary")) == 72,
        "Replay incomplete",
    )
    require(len(read("e3_candidate")) == 15, "Missing E3 follow-up")
    for r in inv.itertuples():
        validate_binding(r)
        d = cached(r)
        uid = runid(r.experiment, r.seed)
        parent = "gap3" if r.experiment in ("E1", "E3") else "gap3_ext"
        with np.load(MASKS / (uid + ".npz")) as z, np.load(
            V3 / parent / "acceptance_masks" / (uid + ".npz")
        ) as old:
            require(str(z["target_digest"]) == r.target_digest, uid)
            for k in old.files:
                require(np.array_equal(z[k], old[k]), f"{uid} {k}")
            for lvl in P["H3"]["levels"]:
                mask = z[f"B_qacs_original_{lvl}"]
                require(
                    mask.sum() == r.target_rows * lvl // 100
                    and not mask[d["target_hard_invalid"]].any(),
                    uid,
                )
    np.testing.assert_allclose(pairs.effect, inv.cross - inv.within)
    require(
        read("h1_tests").p_raw.iloc[0] == directional(pairs, "H1")["p_raw"] == 0.0625,
        "H1 mismatch",
    )
    ties = read("tie_sensitivity").query("salt=='primary'")
    for r in read("h2_primary_12").itertuples():
        z = ties[ties.level == r.level].pivot(
            index=KEY, columns="method", values="selective_risk"
        )
        pairs = (z[r.baseline] - z[r.candidate]).rename("effect").reset_index()
        res = directional(pairs, "H2")
        np.testing.assert_allclose(
            [res["mean_effect"], res["p_raw"]], [r.mean_effect, r.p_raw]
        )
    dispositions = read("attack_dispositions")
    require(
        (
            dispositions.tp_accepted
            + dispositions.fn_accepted
            + dispositions.inspected_attacks
            == dispositions.total_attacks
        ).all(),
        "Accounting",
    )
    for r in read("h3_primary_6").itertuples():
        res = pair_rf(read("h3_rf_baseline"), dispositions, r.level, r.endpoint)
        np.testing.assert_allclose(
            [res["mean_effect"], res["p_raw"]], [r.mean_effect, r.p_raw]
        )
        require(
            r.valid_draws == P["bootstrap"]["draws"], "Incomplete conditional intervals"
        )
    simulate()
    outcomes = register()
    summary = dict(
        version=P["version"],
        status="verified",
        protected_unchanged=len(inputs["protected"]),
        runs=len(inv),
        distinct_forest_hashes=inv.model_sha256.nunique(),
        target_digests=inv.target_digest.nunique(),
        all_historical_masks_identical=len(df),
        ablation_rows=1728,
        primary_tests=len(outcomes),
        criteria_met=int((outcomes.decision == "criterion met").sum()),
    )
    files = [
        *TABLES.glob("*.csv"),
        *FIG.glob("*.png"),
        *MASKS.glob("*.npz"),
        *OUT.glob("*.py"),
        *OUT.glob("tests/*.py"),
        OUT / "protocol.yaml",
        MAN / "inputs.json",
    ]
    save(
        MAN / "verification.json",
        dict(summary, sha256={f.relative_to(OUT).as_posix(): sha(f) for f in files}),
    )
    print(summary)
