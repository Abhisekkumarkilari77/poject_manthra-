"""Separate the frozen CSV gates, the foundation prediction cache and CIC development."""
import itertools
import json
import numpy as np
import pandas as pd
from scripts.v9_integrity import ROOT, OLD, OUT, save
from src.evaluation.remaining_gap_gate import (
    evaluate_gap2,
    evaluate_gap3,
    evaluate_gap4,
    evaluate_gap5,
    load_remaining_gap_config,
)
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)
from src.proposed.risk import aurc

RES = ROOT / "results"
TABLE = RES / "tables/remaining_gaps"


def sign_test(gains, margin):
    x = np.asarray(gains) - margin
    signs = np.array(list(itertools.product([-1, 1], repeat=len(x))))
    return float((signs.dot(x) >= x.sum() - 1e-12).mean())


def holm_audit():
    """Verify complete within-row ties before applying the degenerate null convention."""
    from statsmodels.stats.multitest import multipletests

    directory = RES / "v3/gap4_ext"
    table = pd.read_csv(directory / "phase5/h4_6dir_statistical_results.csv")
    rows = pd.read_csv(
        directory / "phase3/attack_flow_results_6dir.csv",
        usecols=[
            "experiment",
            "attack_type",
            "budget",
            "orig_flow_id",
            "silent_evasion",
        ],
    )
    table["degenerate_all_ties"] = False
    for i, row in table[table.p_raw.isna()].iterrows():
        if row.hypothesis_part != "H4a_budget_effect":
            raise ValueError("Unexpected missing statistic")
        subset = rows[
            (rows.experiment == row.experiment)
            & (rows.attack_type == row.comparison.split(":")[0])
        ]
        matches = subset.pivot_table(
            index="orig_flow_id",
            columns="budget",
            values="silent_evasion",
            aggfunc="mean",
        ).dropna()
        if (
            len(matches) != row.n_matched_flows
            or matches.shape[1] < 3
            or not matches.nunique(axis=1).eq(1).all()
        ):
            raise ValueError("Undefined result lacks an all-tied matched sample")
        table.loc[i, ["stat", "p_raw", "degenerate_all_ties"]] = [0.0, 1.0, True]
    reject, adjusted, _, _ = multipletests(table.p_raw, method="holm")
    table["p_holm"] = adjusted
    table["significant_holm_0_05"] = reject
    table.to_csv(OUT / "historical_holm_sensitivity.csv", index=False)


def history():
    foundation = RES / "foundation/optimized"
    replay = []
    for seed in [11, 22, 42]:
        risk = pd.read_csv(foundation / f"risk_{seed}.csv")
        for exp, g in risk.groupby("experiment"):
            with np.load(foundation / f"{exp}_{seed}.npz") as d, np.load(
                foundation / f"{exp}_{seed}_scores.npz"
            ) as s:
                error = d["y"] != d["h"]
                tie = np.random.default_rng(seed).random(len(error))
                for row in g.itertuples():
                    value = float(aurc(error, s[row.method]))
                    order = np.lexsort((tie, s[row.method]))
                    replayed = float(
                        np.mean(error[order].cumsum() / np.arange(1, len(error) + 1))
                    )
                    replay.append(
                        dict(
                            experiment=exp,
                            seed=seed,
                            method=row.method,
                            reported=row.aurc,
                            stable_aurc=value,
                            stable_difference=value - row.aurc,
                            original_tie_aurc=replayed,
                            difference=replayed - row.aurc,
                            n=len(error),
                        )
                    )
    pd.DataFrame(replay).to_csv(OUT / "prediction_replay.csv", index=False)
    cfg = load_remaining_gap_config()
    risk = pd.read_csv(TABLE / "risk_evidence.csv")
    policy = pd.read_csv(TABLE / "selective_results.csv")
    quality = pd.read_csv(TABLE / "robustness_quality.csv")
    shap = pd.read_csv(TABLE / "shap_reliability.csv")
    risk = risk[risk.method != "logistic_group"]
    g2 = evaluate_gap2(risk, cfg["gap2"])
    g3 = evaluate_gap3(policy, cfg["gap3"])
    g4 = evaluate_gap4(quality, cfg["gap4"])
    g5 = evaluate_gap5(pd.read_csv(TABLE / "shap_pair_counts.csv"), shap, cfg["gap5"])
    if "direction_improvements" in g2:
        gains = list(g2["direction_improvements"].values())
        ps = [sign_test(gains, m) for m in [0, 0.1]]
        g2["sign_flip_tests_zero_and_ten_percent"] = ps
        g2["holm"] = [min(1, max(min(ps) * 2, p)) for p in ps]
    cert = []
    for row in policy[policy.method == "rf_no_abstention"].itertuples():
        neg = int(row.n_accepted - row.total_attacks)
        fp = round(row.fpr_all * neg)
        if abs(fp - row.fpr_all * neg) > 1e-5:
            raise ValueError("Nonintegral false positives")
        y = np.arange(row.n_accepted) >= neg
        pred = (np.arange(len(y)) < fp) | (
            np.arange(len(y)) >= len(y) - row.accepted_tp
        )
        for cov, cap in zip(
            cfg["gap3"]["coverages"], cfg["gap3"]["accepted_fpr_limits"]
        ):
            cert.append(
                dict(
                    experiment=row.experiment,
                    seed=row.seed,
                    **compute_feasibility_certificate(y, pred, cov, cap),
                )
            )
    save("csv_oracles.json", cert)
    b = RES / "track_b_v3"
    noise = pd.read_csv(b / "gap4_robustness.csv")
    cost = pd.read_csv(b / "gap6_cost.csv")
    cost["replayed"] = 100 * (1 - cost.t_triggered_s / cost.t_always_s)
    rel = pd.read_csv(RES / "root_cause_fix/gap5/gap5_500_reliability.csv")
    original = pd.read_csv(RES / "proposed_gaps/gap5.csv")
    transfer = pd.read_csv(RES / "proposed_gaps/gap1_csv/target_metrics.csv")
    transfer["recomputed"] = (
        transfer.balanced_accuracy.ge(0.65)
        & transfer.attack_recall.ge(0.65)
        & transfer.fpr.le(0.20)
        & ~transfer.collapse
    )
    if not transfer.recomputed.equals(transfer.gate_pass):
        raise ValueError("Historical gate disagreement")
    rel["separation"] = rel.correct_mean - rel.incorrect_mean
    rel["meets"] = (
        rel.separation.ge(0.05)
        & rel.additivity_rmse.le(0.001)
        & rel.model_randomisation_cosine.le(0.5)
        & rel.n_pairs.ge(500)
    )
    rel.to_csv(OUT / "shap_audit.csv", index=False)
    cic = [pd.read_csv(OLD / f"cic_crossday_gap{i}.csv") for i in range(1, 7)]
    a = cic[0]
    passed = (
        (a.balanced_accuracy >= 0.65)
        & (a.attack_recall >= 0.65)
        & (a.fpr <= 0.2)
        & ~a.collapse
    )
    av = cic[1][["aurc_u", "aurc_d", "aurc_vpca"]].mean().min()
    gain = 1 - cic[1].aurc_fusion.mean() / av
    per_day = 1 - cic[1].aurc_fusion / cic[1][["aurc_u", "aurc_d", "aurc_vpca"]].min(
        axis=1
    )
    gates = [
        dict(
            cic_passes=int(passed.sum()),
            checks=len(a),
            uniform_E1_E6="blocked",
            csv_pass=int(transfer.recomputed.sum()),
            csv_checks=len(transfer),
        ),
        dict(csv=g2, cic_gain=float(gain), cic_against_each_day_best=per_day.tolist()),
        dict(
            csv=g3,
            infeasible=sum(not row["oracle_feasible"] for row in cert),
            checks=len(cert),
            cic_zero_auto_recall_rows=int(cic[2].auto_recall.eq(0).sum()),
        ),
        dict(
            csv=g4,
            track_b_separate=noise.loc[noise.recall_loss > 0.05].to_dict("records"),
        ),
        dict(
            csv=g5,
            original_signed_pass=int(original.mean_separation.ge(0.05).sum()),
            original_runs=len(original),
            separate_500_cohort=dict(
                pairs=int(rel.n_pairs.sum()),
                passed=int(rel.meets.sum()),
                missing_separation=int(rel.separation.isna().sum()),
                max_rmse=float(rel.additivity_rmse.max()),
                max_randomisation=float(rel.model_randomisation_cosine.max()),
            ),
        ),
        dict(
            track_b_percent=float(cost.replayed.mean()),
            max_timing_discrepancy=float(abs(cost.replayed - cost.saving_pct).max()),
            cic_reported_mean_percent=float(cic[5].saving_pct.mean()),
            fidelity="unverified for new candidates",
        ),
        dict(
            csv_failed_flags=int(
                (~risk.leakage_passed | ~risk.source_groups_disjoint).sum()
            ),
            distinct_historical_target_hashes=int(risk.target_cohort_sha256.nunique()),
            untouched_confirmatory=False,
        ),
    ]
    save("history.json", gates)
    tables = {f"CIC historical gap {i}": t for i, t in enumerate(cic, 1)}
    tables.update(
        csv_risk=risk,
        csv_policy=policy,
        csv_noise=quality,
        csv_shap=shap,
        original_signed=original,
        transfer=transfer,
        separate_500=rel,
        track_b_noise=noise,
        track_b_cost=cost,
        foundation=pd.DataFrame(replay),
    )
    for name, df in tables.items():
        df.assign(scope=name).to_csv(
            OUT / ("table_" + name.replace(" ", "_") + ".csv"), index=False
        )


if __name__ == "__main__":
    history()
