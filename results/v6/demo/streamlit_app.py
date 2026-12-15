"""QACS-IDS Benchmark Demonstration Dashboard (Streamlit).

Benchmark-based interactive demonstration using the sealed 200-tree QACS-IDS models
and verified V6 experimental outputs. Not a validated production network security system.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))

from common_v3_loader import FEATURES_6, iter_all_18_bundles  # noqa: E402
from src.explainability.shap_explainer import RFShap  # noqa: E402

st.set_page_config(page_title="QACS-IDS Benchmark Demo", layout="wide")


@st.cache_resource
def load_selected_bundle(exp: str, seed: int):
    for e, src, tgt, s, bundle, test in iter_all_18_bundles():
        if e == exp and s == seed:
            return bundle, test
    raise RuntimeError(f"Bundle not found: {exp} seed={seed}")


def main() -> None:
    st.title("QACS-IDS — Risk-Aware Lightweight IDS Demonstration")
    st.caption("Benchmark-based demonstration (CIC-IDS2017, UNSW-NB15, ToN-IoT). Not a production network appliance.")

    with st.sidebar:
        st.header("Configuration")
        exp = st.selectbox("Cross-Benchmark Direction", ["E1", "E2", "E3", "E4", "E5", "E6"], index=0)
        seed = st.selectbox("Seed", [11, 22, 42], index=0)
        uploaded = st.file_uploader("Upload Compatible Flow CSV (optional)", type=["csv"])
        n_rows = st.slider("Sample Rows to Analyze", 50, 500, 200, step=50)

    bundle, test = load_selected_bundle(exp, seed)
    system = bundle["system"]

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURES_6 if c not in raw_df.columns]
        if missing:
            st.error(f"Uploaded CSV missing required features: {missing}")
            return
        df_in = raw_df[FEATURES_6].iloc[:n_rows].copy()
        y_true = raw_df["label"].iloc[:n_rows].to_numpy() if "label" in raw_df.columns else None
    else:
        df_in = test.raw[FEATURES_6].iloc[:n_rows].copy()
        y_true = np.asarray(test.y[:n_rows])

    dec = system.decide(df_in)
    out_df = df_in.copy()
    out_df["p_attack"] = np.round(dec["p"], 4)
    out_df["prediction"] = np.where(dec["label"] == 1, "Attack", "Normal")
    out_df["U_uncertainty"] = np.round(dec["U"], 4)
    out_df["D_domain"] = np.round(dec["D"], 4)
    out_df["V_rules"] = np.round(dec["V"], 4)
    out_df["R_risk"] = np.round(dec["R"], 4)
    out_df["hard_invalid"] = dec["hard_invalid"]
    out_df["decision"] = np.where(dec["accept"], "Accept", "Inspect")
    if y_true is not None:
        out_df["true_label"] = y_true

    tabs = st.tabs([
        "Overview & Flow Analysis",
        "Risk & Inspection Queue",
        "Explainable AI (SHAP)",
        "Performance Analytics",
        "Research Validation (Gaps 1-8)",
    ])

    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flows Analyzed", len(out_df))
        c2.metric("Predicted Attacks", int((dec["label"] == 1).sum()))
        c3.metric("Accepted (Auto)", int(dec["accept"].sum()))
        c4.metric("Sent to Inspection", int((~dec["accept"]).sum()))
        st.dataframe(out_df.head(50), use_container_width=True)

    with tabs[1]:
        st.subheader("Inspection Queue (High-Risk or Hard-Invalid Flows)")
        insp_df = out_df[out_df["decision"] == "Inspect"]
        st.write(f"Total flagged for inspection: **{len(insp_df)} / {len(out_df)}**")
        st.dataframe(insp_df.head(50), use_container_width=True)

    with tabs[2]:
        st.subheader("Risk-Triggered SHAP Explanations (Inspected Flows Only)")
        insp_idx = np.flatnonzero(~dec["accept"])[:25]
        if len(insp_idx) == 0:
            st.info("No flows were flagged for inspection in this slice.")
        else:
            explainer = RFShap(system.clf, bundle["s_train"].X, max_bg=200, seed=seed, feature_names=FEATURES_6)
            X_sc = system.pre.transform(df_in.iloc[insp_idx])
            phi = explainer.phi(X_sc)
            phi_df = pd.DataFrame(phi, columns=FEATURES_6)
            phi_df.insert(0, "flow_index", insp_idx)
            st.dataframe(phi_df, use_container_width=True)

    with tabs[3]:
        st.subheader("Lightweight Performance & V6 Summaries")
        for title, rel in [
            ("Lightweight Benchmark", "results/v6/final/lightweight_benchmark.csv"),
            ("LODO vs Single Source", "results/v6/lodo/lodo_vs_single_source.csv"),
            ("Gap 6 Strategy Summary", "results/v6/gap6/gap6_strategy_summary.csv"),
        ]:
            p = ROOT / rel
            if p.exists():
                st.markdown(f"**{title}**")
                st.dataframe(pd.read_csv(p), use_container_width=True)

    with tabs[4]:
        st.subheader("Research Validation Matrix (Gaps 1-8)")
        mat_p = ROOT / "results/v6/FINAL_COMPLETION_MATRIX.csv"
        if mat_p.exists():
            st.dataframe(pd.read_csv(mat_p), use_container_width=True)


if __name__ == "__main__":
    main()
