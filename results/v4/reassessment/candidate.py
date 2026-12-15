"""Secondary E3 study using sealed partitions, with legacy and corrected calibrations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from common import ROOT, V3, P, compare, require, table, valid_source
from scripts.run_gap_evidence import select_source_threshold
from src.evaluation.replay import load_bundle, sealed_runs
from src.utils.leakage import DataSplit
from src.models.calibration import ProbCalibrator
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.uncertainty import uncertainty
from src.defense.domain_score import KNNDomainScore
from run_v3_pipeline import stable_tie_keys
from measurement import metrics, rank, prefix


def e3(dispositions):
    rows = []
    sealed = sealed_runs(ROOT)
    for seed in P["seeds"]:
        m = sealed["E3", seed]
        bundle, test = load_bundle(m, ROOT)
        sys = bundle["system"]
        tr, sel = bundle["s_train"], bundle["s_val"]
        valid_source(sel.role)
        files = {k: ROOT / m["run_directory"] / v for k, v in m["output_paths"].items()}
        idx = np.load(files["partition_calibration"])
        with np.load(files["evaluation_inputs"]) as z:
            raw = pd.DataFrame(z["source"][idx], columns=z["columns"].tolist())
            cal = DataSplit(
                "cal",
                "source_calibration",
                sys.pre.transform(raw),
                z["source_labels"][idx],
                raw,
            )
        frac = tr.y.mean()
        sw = np.where(tr.y == 1, 0.5 / frac, 0.5 / (1 - frac))
        require(tr.role == "source_train", "HGB source train")
        model = HistGradientBoostingClassifier(
            max_iter=150, max_depth=8, learning_rate=0.08, random_state=seed
        )
        model.fit(tr.X, tr.y, sample_weight=sw)
        prob = ProbCalibrator(method="isotonic").fit(
            model.predict_proba(cal.X)[:, 1], cal.y, cal
        )
        ps = prob.predict(model.predict_proba(sel.X)[:, 1])
        threshold = float(
            select_source_threshold(sel.y, ps, max_fpr=0.05, objective="attack_recall")
        )
        dom = KNNDomainScore(k=5, max_ref=50000, seed=seed).fit(tr, sel)
        vs, hs = sys.val.score(sel.raw)
        us, ds = uncertainty(ps), dom.score(sel.X)
        correct = (ps >= threshold) == sel.y
        # Preserve the original call's reversed argument roles only for replication.
        legacy = calibrate_weights_and_tau(
            us, ds, vs, hard=correct, correct=hs, s_val=sel
        )
        fixed = calibrate_weights_and_tau(
            us, ds, vs, hard=hs, correct=correct, s_val=sel
        )
        pt = prob.predict(model.predict_proba(test.X)[:, 1])
        u, d = uncertainty(pt), dom.score(test.X)
        v, h = sys.val.score(test.raw)
        ids = np.arange(len(pt))
        for method, fit, namespace in [
            ("hgb_full_100", None, None),
            ("hgb_qacs_80", legacy, "hgb"),
            ("hgb_corrected_80", fixed, "tie"),
        ]:
            mask = np.ones(len(pt), bool)
            if fit:
                wu, wd, wv = fit["weights"]
                scores = wu * u + wd * d + wv * v
                ties = stable_tie_keys(ids, "cic", f"{namespace}_s{seed}")
                mask = prefix(rank(scores, ~h, ties), len(pt), 80)
            rows.append(
                dict(
                    model="E3_HGB_balanced",
                    seed=seed,
                    method=method,
                    level=100 if fit is None else 80,
                    threshold=threshold,
                    **metrics(test.y, pt >= threshold, mask),
                )
            )
        print("E3 HGB", seed, flush=True)
    df = pd.DataFrame(rows)
    compare(
        df[df.method != "hgb_corrected_80"],
        V3 / "gap3_ext/tables/retrained_e3_selective.csv",
        ["seed", "method", "model"],
        [
            "threshold",
            "coverage",
            "fpr_accepted",
            "selective_risk",
            "tp_accepted",
            "fp_accepted",
            "fn_accepted",
            "inspected_attacks",
        ],
    )
    rf = dispositions[
        (dispositions.experiment == "E3") & dispositions.level.isin([80, 100])
    ].copy()
    rf["model"] = "E3_RF_frozen"
    rf["threshold"] = rf.seed.map(rf[rf.level == 100].set_index("seed").threshold)
    table("e3_candidate", pd.concat([df, rf[df.columns]], ignore_index=True))
