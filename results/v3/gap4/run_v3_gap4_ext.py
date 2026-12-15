"""Rebuild the six-direction analysis from the fixed offline V3 observations."""
from itertools import product
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from extension_audit import (
    V3,
    ROOT,
    FOLDER as V3_G4_EXT_DIR,
    SEEDS,
    NEW,
    FEATURE_COLS,
    require,
    sha,
    write,
    verify,
    preflight,
    row_input_sha256,
    validate_robustness_dataframe,
)

ALL_DIRECTIONS = tuple(f"E{i}" for i in range(1, 7))
ATTACK_TYPES = ("transfer", "score", "label")
BUDGETS = (25, 50, 100, 250)
GRID = ["experiment", "seed", "attack_type", "budget"]
DEST = V3_G4_EXT_DIR / "phase3/attack_flow_results_6dir.csv"


def holm_adjust(p):
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return adjusted


def observations():
    def read(f):
        return pd.read_csv(f, dtype={"target_group_hash": str})

    base = read(V3 / "gap4/phase3/attack_flow_results.csv")
    parts = [DEST.parent / f"partial_{e}_s{s}.csv" for e, s in product(NEW, SEEDS)]
    if all(f.exists() for f in parts):
        extension = pd.concat([read(f) for f in parts], ignore_index=True)
    else:
        frozen = read(DEST)
        extension = frozen[frozen.experiment.isin(NEW)]
    require(len(base) == 14400 and len(extension) == 28800, "Archive size")
    return pd.concat([base, extension], ignore_index=True)


def validate_6dir(df):
    inv = pd.read_csv(ROOT / "results/v4/reassessment/tables/run_inventory.csv")
    models = inv.set_index(["experiment", "seed"]).model_sha256.to_dict()
    audit = validate_robustness_dataframe(df, expected_model_hashes=models)
    require(
        set(df.groupby(GRID).groups)
        == set(product(ALL_DIRECTIONS, SEEDS, ATTACK_TYPES, BUDGETS)),
        "Unexpected grid",
    )
    require(
        df.perturbation_valid.eq(True).all()
        and (df.groupby(["experiment", "seed", "orig_flow_id"]).size() == 12).all(),
        "Incomplete valid pairs",
    )
    require(
        df[["attempted_queries", "deployed_queries", "valid_count", "invalid_count"]]
        .ge(0)
        .all()
        .all(),
        "Negative count",
    )
    require(
        np.array_equal(
            [row_input_sha256(x) for x in df[FEATURE_COLS].to_numpy()],
            df.scored_input_sha256,
        ),
        "Input hash",
    )
    require(
        (df.silent_evasion == (df.rf_evasion & df.adv_accept)).all(),
        "Transition mismatch",
    )
    require(
        (df.blocked_by_inspect == (df.rf_evasion & ~df.adv_accept)).all(),
        "Review mismatch",
    )
    for exp, (_, target) in NEW.items():
        cp = V3 / "gap1/cache"
        raw = pd.read_parquet(cp / (target + ".parquet"))[FEATURE_COLS]
        labels = np.load(cp / (target + "_y.npy"))
        sub = df[df.experiment == exp]
        ids = sub.orig_flow_id.to_numpy()
        require((ids >= 0).all() and (labels[ids] == 1).all(), "Target IDs")
        h = pd.util.hash_pandas_object(
            raw.iloc[ids].astype(float).round(6), index=False
        )
        require(
            np.array_equal(h.to_numpy().astype(str), sub.target_group_hash),
            "Target group",
        )
    return dict(
        audit, valid_rows=len(df), model_hashes=len(models), input_hashes=len(df)
    )


def run_all():
    for sub in ("phase2", "phase3", "phase4", "phase5", "figures", "manifests"):
        (V3_G4_EXT_DIR / sub).mkdir(parents=True, exist_ok=True)
    preflight()
    flow_df = observations()
    audit_res = validate_6dir(flow_df)
    temp = DEST.with_suffix(".tmp")
    flow_df.to_csv(temp, index=False, lineterminator="\n")
    temp.replace(DEST)
    write(
        V3_G4_EXT_DIR / "phase2/integrity_audit_6dir.json",
        dict(audit_res, archive_sha256=sha(DEST)),
    )
    # Per-config (216 rows) & aggregated (72 rows) summaries
    cfg_rows = []
    for (exp, seed, atk_type, budget), g in flow_df.groupby(
        ["experiment", "seed", "attack_type", "budget"]
    ):
        n_total = len(g)
        valid_g = g[g["perturbation_valid"]]
        n_valid = len(valid_g)
        n_invalid = n_total - n_valid
        stratum_a_valid = valid_g[valid_g["clean_stratum"] == "A_detected_accepted"]
        n_stratum_a_valid = len(stratum_a_valid)
        invalid_g = g[~g["perturbation_valid"]]
        cfg_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "attack_type": atk_type,
                "budget": budget,
                "n_flows": n_total,
                "n_valid": n_valid,
                "n_invalid": n_invalid,
                "valid_perturbation_rate": n_valid / n_total,
                "invalid_inspect_rate": float((~invalid_g["adv_accept"]).mean())
                if n_invalid > 0
                else float("nan"),
                "unconditional_valid_evasion_rate": float(
                    valid_g["silent_evasion"].mean()
                )
                if n_valid > 0
                else float("nan"),
                "rf_evasion_rate_valid": float(valid_g["rf_evasion"].mean())
                if n_valid > 0
                else float("nan"),
                "inspect_capture_rate_valid": float((~valid_g["adv_accept"]).mean())
                if n_valid > 0
                else float("nan"),
                "stratum_a_valid_count": n_stratum_a_valid,
                "conditional_new_evasion_rate": float(
                    stratum_a_valid["newly_evaded"].mean()
                )
                if n_stratum_a_valid > 0
                else float("nan"),
                "mean_delta_risk_valid": float(valid_g["delta_risk"].mean())
                if n_valid > 0
                else float("nan"),
                "mean_deployed_queries": float(g["deployed_queries"].mean()),
            }
        )
    cfg_df = pd.DataFrame(cfg_rows)
    cfg_df.to_csv(V3_G4_EXT_DIR / "phase3/attack_summary_6dir.csv", index=False)

    agg_df = (
        cfg_df.groupby(["experiment", "attack_type", "budget"])[
            [
                "valid_perturbation_rate",
                "unconditional_valid_evasion_rate",
                "rf_evasion_rate_valid",
                "inspect_capture_rate_valid",
                "stratum_a_valid_count",
                "conditional_new_evasion_rate",
                "mean_delta_risk_valid",
                "mean_deployed_queries",
            ]
        ]
        .mean()
        .reset_index()
    )
    agg_df.to_csv(
        V3_G4_EXT_DIR / "phase4/transition_and_capture_metrics_6dir.csv", index=False
    )

    # Phase 5: H4 inferential tests across all 6 directions
    h4_rows = []
    for exp in ALL_DIRECTIONS:
        sub_exp = flow_df[flow_df["experiment"] == exp]
        flow_lvl = (
            sub_exp.groupby(["attack_type", "budget", "orig_flow_id"])[
                ["silent_evasion", "rf_evasion", "delta_risk"]
            ]
            .mean()
            .reset_index()
        )
        for atk_type in ATTACK_TYPES:
            piv = (
                flow_lvl[flow_lvl["attack_type"] == atk_type]
                .pivot(index="orig_flow_id", columns="budget", values="silent_evasion")
                .dropna()
            )
            means = {b: float(piv[b].mean()) for b in BUDGETS}
            if len(piv) >= 10 and (np.ptp(piv.to_numpy(), axis=1) > 0).any():
                stat, pval = stats.friedmanchisquare(
                    *(piv[b].to_numpy() for b in BUDGETS)
                )
            else:
                stat, pval = 0.0, 1.0
            h4_rows.append(
                {
                    "experiment": exp,
                    "hypothesis_part": "H4a_budget_effect",
                    "comparison": f"{atk_type}: Q=25..250",
                    "n_matched_flows": int(len(piv)),
                    "stat": float(stat) if np.isfinite(stat) else float("nan"),
                    "p_raw": float(pval),
                    "effect_summary": f"Q25={means[25]:.4f} -> Q250={means[250]:.4f}",
                }
            )

        piv_t = (
            flow_lvl[flow_lvl["budget"] == 250]
            .pivot(index="orig_flow_id", columns="attack_type", values="silent_evasion")
            .dropna()
        )
        if len(piv_t) >= 10 and (np.ptp(piv_t.to_numpy(), axis=1) > 0).any():
            stat_t, pval_t = stats.friedmanchisquare(
                *(piv_t[a].to_numpy() for a in ATTACK_TYPES)
            )
        else:
            stat_t, pval_t = 0.0, 1.0
        h4_rows.append(
            {
                "experiment": exp,
                "hypothesis_part": "H4b_attack_type_effect",
                "comparison": "Q=250: transfer vs score vs label",
                "n_matched_flows": int(len(piv_t)),
                "stat": float(stat_t) if np.isfinite(stat_t) else float("nan"),
                "p_raw": float(pval_t),
                "effect_summary": ", ".join(
                    f"{a}={piv_t[a].mean():.4f}" for a in ATTACK_TYPES
                ),
            }
        )

        for atk_type in ATTACK_TYPES:
            sub_q = flow_lvl[
                (flow_lvl["attack_type"] == atk_type) & (flow_lvl["budget"] == 250)
            ]
            diff = sub_q["rf_evasion"].to_numpy() - sub_q["silent_evasion"].to_numpy()
            if np.any(diff != 0):
                w_stat, w_p = stats.wilcoxon(diff, alternative="greater")
            else:
                w_stat, w_p = 0.0, 1.0
            h4_rows.append(
                {
                    "experiment": exp,
                    "hypothesis_part": "H4c_qacs_vs_ungated_rf",
                    "comparison": f"{atk_type} @ Q=250: rf_evasion - silent_evasion",
                    "n_matched_flows": int(len(sub_q)),
                    "stat": float(w_stat),
                    "p_raw": float(w_p),
                    "effect_summary": f"blocked_by_inspect={float(diff.mean()):.4f}",
                }
            )

    h4_df = pd.DataFrame(h4_rows)
    require(np.isfinite(h4_df.p_raw).all() and len(h4_df) == 42, "H4 completeness")
    h4_df["p_holm"] = holm_adjust(h4_df["p_raw"].to_numpy())
    h4_df["significant_holm_0_05"] = h4_df["p_holm"] < 0.05
    h4_df.to_csv(V3_G4_EXT_DIR / "phase5/h4_6dir_statistical_results.csv", index=False)

    chart(agg_df)
    write(V3_G4_EXT_DIR / "manifests/protected_files_verification.json", verify())
    print(audit_res, "H4", int(h4_df.significant_holm_0_05.sum()), "of 42")


def chart(agg_df):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), sharey=True)
    names = [
        "CIC → UNSW",
        "CIC → ToN",
        "UNSW → CIC",
        "UNSW → ToN",
        "ToN → CIC",
        "ToN → UNSW",
    ]
    colors = ["#4265A6", "#117C79", "#B65324"]
    for ax, exp in zip(axes.flat, ALL_DIRECTIONS):
        sub = agg_df[agg_df["experiment"] == exp]
        for atk_type, color in zip(ATTACK_TYPES, colors):
            s2 = sub[sub["attack_type"] == atk_type].sort_values("budget")
            ax.plot(
                s2["budget"],
                s2["unconditional_valid_evasion_rate"],
                marker="o",
                color=color,
                markerfacecolor="white",
                label=f"{atk_type} (QACS)",
            )
            ax.plot(
                s2["budget"],
                s2["rf_evasion_rate_valid"],
                marker="x",
                color=color,
                linestyle="--",
                label=f"{atk_type} (RF)",
            )
        ax.set_title(
            f"{exp}   {names[ALL_DIRECTIONS.index(exp)]}", loc="left", fontweight="bold"
        )
        ax.set_xticks(BUDGETS)
        ax.set_ylim(-0.02, 1.06)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.supylabel("Miss rate on valid observations", x=0.015, fontsize=11)
    fig.supxlabel("Query budget", y=0.115, fontsize=11)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        frameon=False,
        ncol=6,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.03),
    )
    fig.tight_layout(rect=(0.025, 0.14, 1, 1))
    fig.savefig(V3_G4_EXT_DIR / "figures/attack_vs_budget_6dir.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_all()
