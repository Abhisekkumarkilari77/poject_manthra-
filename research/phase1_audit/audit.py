"""Phase 1: can the final study be reproduced? Final test labels are never used here.

usage: audit.py build | refit | one_thread | check
build: rebuilds both flow tables from the raw archives in a scratch folder and compares them with the locked ones.
refit: trains all 216 frozen detectors again and compares every prediction with the locked detector, final flows included.
check: features, splits, copies, pass criteria and the seed table.
"""
from __future__ import annotations

import json
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
warnings.filterwarnings("ignore")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.utils.label_vault import file_sha256  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features, valid_change  # noqa: E402
from src.xids.final import CFG, OUT as FINAL, attack_flows, dev_labels, groups, is_holdout, robust_recall, rows  # noqa: E402

OUT = ROOT / "results/phase1_audit"
SEEDS = CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]
NAMES = CFG["datasets"]
WITHIN = {"cic": "E01", "unsw": "E02"}

# name, formula, unit, can the sender change it, how the two exports supply it
CONTRACT = [
    ("log_duration", "ln(1 + d)", "log seconds", "yes"),
    ("log_fwd_packets", "ln(1 + pf)", "log packets", "yes"),
    ("log_bwd_packets", "ln(1 + pb)", "log packets", "no"),
    ("log_fwd_bytes", "ln(1 + bf)", "log IP bytes", "yes"),
    ("log_bwd_bytes", "ln(1 + bb)", "log IP bytes", "no"),
    ("fwd_mean_size", "bf / pf / 1500; 0 if pf = 0", "share of 1500 bytes", "yes"),
    ("bwd_mean_size", "bb / pb / 1500; 0 if pb = 0", "share of 1500 bytes", "no"),
    ("log_packet_rate", "ln(1 + (pf + pb) / max(d, 0.001))", "log packets per second", "yes"),
    ("log_byte_rate", "ln(1 + (bf + bb) / max(d, 0.001))", "log IP bytes per second", "yes"),
    ("fwd_packet_share", "pf / (pf + pb)", "share", "yes"),
    ("fwd_byte_share", "bf / max(bf + bb, 1)", "share", "yes"),
    ("no_reply", "1 if pb = 0, else 0", "flag", "no"),
    ("is_udp", "1 for UDP, 0 for TCP", "flag", "no")]


def by_hand(p):
    """The 13 formulas of CONTRACT written again, one at a time, without the project's function."""
    d, pf, pb, bf, bb, udp = p.T
    size = lambda b, n: np.where(n > 0, b / np.where(n > 0, n, 1) / 1500, 0)
    t = np.where(d < 0.001, 0.001, d)
    return np.column_stack([np.log(1 + d), np.log(1 + pf), np.log(1 + pb), np.log(1 + bf), np.log(1 + bb), size(bf, pf), size(bb, pb),
                            np.log(1 + (pf + pb) / t), np.log(1 + (bf + bb) / t), pf / (pf + pb), bf / np.where(bf + bb < 1, 1, bf + bb),
                            (pb == 0) * 1.0, udp])


def build():
    out, locked = [], data.POOL
    with tempfile.TemporaryDirectory() as tmp:
        for name in NAMES:
            data.POOL = Path(tmp)
            audit = data.build(name)
            a, b = pd.read_parquet(Path(tmp) / f"{name}.parquet"), pd.read_parquet(locked / f"{name}.parquet")
            old = json.loads((locked / f"{name}_audit.json").read_text(encoding="utf-8"))
            out.append(dict(dataset=name, rows=len(a), table_identical=bool(a.equals(b)),
                            label_file_identical=file_sha256(Path(tmp) / f"{name}_y.npy") == file_sha256(locked / f"{name}_y.npy"),
                            family_file_identical=bool(pd.read_parquet(Path(tmp) / f"{name}_family.parquet").equals(pd.read_parquet(locked / f"{name}_family.parquet"))),
                            audit_identical=json.loads(json.dumps(audit)) == old))
            print(out[-1], flush=True)
            data.POOL = locked
    pd.DataFrame(out).to_csv(OUT / "rebuild.csv", index=False)


def search_check(d, p, seed):
    """The training search on known attack flows: number of steps, validity, and what ten times more steps add."""
    net, calls = d.model, []
    margin = net.margin
    net.margin = lambda x, scaler=None: calls.append(1) or margin(x, scaler)
    y, start, last = np.ones(len(p), int), margin(features(p)), net.cfg["epochs"] - 1
    out = {}
    for steps in (24, 240):
        net.search = steps
        calls.clear()
        q = net._adversarial(p, y, last, np.random.default_rng([seed, 21]))
        after = margin(features(q))
        out |= {f"steps_{steps}": len(calls) - 1, f"valid_{steps}": bool(valid_change(p, q, net.strength).all()),
                f"never_worse_{steps}": bool((after <= start + 1e-9).all()), f"margin_drop_{steps}": float((start - after).mean()),
                f"caught_{steps}": float((d.probability(features(q)) >= d.threshold).mean())}
    net.search = 24
    del net.margin
    return out


def refit_one(job):
    import run_xids_final as study
    import torch
    torch.set_num_threads(1)
    source, seed = job
    saved = OUT / f"parts/{source}_{seed}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    s = study.split(source, seed)
    locked = joblib.load(FINAL / f"models_{source}_{seed}.joblib")
    dev = features(s["dev"][0])
    final = {t: features(data.flows(t)[rows(t, seed)["final"]]) for t in NAMES}
    out, search = [], []
    q = attack_flows(source, s["rows"]["dev"], dev_labels(source), seed)
    for name, old in locked.items():
        new = study.detector(name, s, source, seed)
        row = dict(source=source, seed=seed, model=name, threshold_locked=old.threshold, threshold_refit=new.threshold)
        for place, x in (("dev", dev), *((f"final_{t}", v) for t, v in final.items())):
            a, b = old.probability(x), new.probability(x)
            row |= {f"{place}_max_probability_gap": float(np.abs(a - b).max()),
                    f"{place}_decisions_changed": int(((a >= old.threshold) != (b >= new.threshold)).sum())}
        m = study.metrics(s["dev"][1], new.probability(dev), new.threshold)
        row |= dict(dev_macro_f1=m["macro_f1"], dev_attack_recall=m["attack_recall"], dev_fpr=m["fpr"])
        if name in ("net_full", "adv_atk_pair", "lightgbm", "monotone_lgbm"):
            _, after = robust_recall(new, q, seed)
            row["dev_recall_after"] = min(after["score", 200], after["decision", 200])
        out.append(row)
        if name == "adv_atk_pair":
            search.append(dict(source=source, seed=seed, **search_check(new, q, seed)))
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps([out, search], default=lambda v: v.item()))
    print("refit", source, seed, flush=True)
    return out, search


def refit():
    with ProcessPoolExecutor(4) as p:
        done = list(p.map(refit_one, [(s, k) for k in SEEDS for s in NAMES]))
    pd.DataFrame([r for d in done for r in d[0]]).to_csv(OUT / "refit.csv", index=False)
    pd.DataFrame([r for d in done for r in d[1]]).to_csv(OUT / "search_check.csv", index=False)


def one_thread_job(job):
    """XGBoost and logistic regression again with one thread: their result depends on the thread count."""
    import run_xids_final as study
    from src.xids.models import Detector, baseline
    from threadpoolctl import threadpool_limits
    source, seed = job
    s, locked, out = study.split(source, seed), joblib.load(FINAL / f"models_{source}_{seed}.joblib"), []
    (p, y), (pv, yv) = s["train"], s["validation"]
    places = {"dev": features(s["dev"][0]), **{f"final_{t}": features(data.flows(t)[rows(t, seed)["final"]]) for t in NAMES}}
    with threadpool_limits(1):
        for name in ("xgboost", "logistic_regression"):
            model = baseline(name, CFG["baselines"][name], seed, float((y == 0).sum() / y.sum()))
            if name == "xgboost":
                model.set_params(n_jobs=1)
            old, new = locked[name], Detector(name, model.fit(features(p), y)).calibrate(features(pv), yv, seed)
            row = dict(source=source, seed=seed, model=name, threshold_gap=abs(old.threshold - new.threshold))
            for place, x in places.items():
                a, b = old.probability(x), new.probability(x)
                row |= {f"{place}_max_probability_gap": float(np.abs(a - b).max()),
                        f"{place}_decisions_changed": int(((a >= old.threshold) != (b >= new.threshold)).sum())}
            out.append(row)
    return out


def one_thread():
    with ProcessPoolExecutor(3) as p:
        done = list(p.map(one_thread_job, [(s, k) for k in SEEDS for s in NAMES]))
    t = pd.DataFrame([r for d in done for r in d])
    t.to_csv(OUT / "refit_one_thread.csv", index=False)
    print(t.drop(columns=["source", "seed"]).groupby("model").max().T.to_string())


def feature_contract():
    from sklearn.metrics import roc_auc_score
    t = pd.DataFrame(CONTRACT, columns=["feature", "formula", "unit", "sender_can_change"])
    t.insert(0, "index", range(13))
    t["cic_bytes"] = "payload + transport headers + 20 per packet"
    t["unsw_bytes"] = "sbytes / dbytes as published"
    for name in NAMES:
        p, y = data.flows(name), dev_labels(name)
        x, z = features(p), by_hand(p)
        t[f"{name}_largest_gap_to_formula"] = np.abs(x - z).max(axis=0)
        t[f"{name}_missing"] = (~np.isfinite(x)).sum(axis=0)
        t[f"{name}_min"], t[f"{name}_median"], t[f"{name}_max"] = x.min(axis=0), np.median(x, axis=0), x.max(axis=0)
        pick = np.random.default_rng(0).choice(np.flatnonzero(y >= 0), 200000, replace=False)
        t[f"{name}_auc_open_flows"] = [roc_auc_score(y[pick], x[pick, j]) for j in range(13)]
    t["same_direction"] = (t.cic_auc_open_flows > .5) == (t.unsw_auc_open_flows > .5)
    t["formula_verified"] = (t.cic_largest_gap_to_formula < 1e-5) & (t.unsw_largest_gap_to_formula < 1e-5)
    t.to_csv(OUT / "feature_contract.csv", index=False)
    return t


def splits_and_copies():
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import QuantileTransformer
    audit, copies = [], []
    for name in NAMES:
        p, g, held, y = data.flows(name), groups(name), is_holdout(name), dev_labels(name)
        no_time = pd.util.hash_pandas_object(pd.DataFrame(p[:, 1:]), index=False).to_numpy()
        everything = pd.util.hash_pandas_object(pd.DataFrame(p.round(6)), index=False).to_numpy()
        assert not np.isin(g[held], g[~held]).any()
        opened = pd.DataFrame(dict(k=no_time[~held], y=y[~held])).groupby("k").y.agg(["mean", "size"])
        mixed = opened[(opened["mean"] > 0) & (opened["mean"] < 1)]
        finals = []
        for seed in SEEDS:
            r = rows(name, seed)
            parts = {k: set(g[v].tolist()) for k, v in r.items()}
            shared = sum(len(parts[a] & parts[b]) for i, a in enumerate(parts) for b in list(parts)[i + 1:])
            finals.append(r["final"])
            audit.append(dict(dataset=name, seed=seed, **{f"{k}_rows": len(v) for k, v in r.items()},
                              rows_repeated=int(sum(len(v) - len(np.unique(v)) for v in r.values())), groups_shared_between_parts=shared,
                              holdout_rows_in_open_parts=int(held[np.r_[r["train"], r["validation"], r["dev"]]].sum()),
                              open_rows_in_final=int((~held[r["final"]]).sum()), masked_labels_in_open_parts=int((y[np.r_[r["train"], r["validation"], r["dev"]]] < 0).sum()),
                              train_attack_share=float(y[r["train"]].mean()), dev_attack_share=float(y[r["dev"]].mean())))
            x, xf = features(p[r["train"]]), features(p[np.random.default_rng(seed).choice(r["final"], 5000, replace=False)])
            scale = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed).fit(x)
            near = NearestNeighbors(n_neighbors=1).fit(np.clip(scale.transform(x), -5, 5))
            far = near.kneighbors(np.clip(scale.transform(xf), -5, 5))[0][:, 0]
            copies.append(dict(dataset=name, seed=seed, final_equal_to_train=float(np.isin(everything[r["final"]], everything[r["train"]]).mean()),
                               final_equal_except_duration=float(np.isin(no_time[r["final"]], no_time[r["train"]]).mean()),
                               dev_equal_except_duration=float(np.isin(no_time[r["dev"]], no_time[r["train"]]).mean()),
                               **{f"nearest_training_flow_within_{d}": float((far <= d).mean()) for d in (0.01, 0.1, 0.5)}))
        audit[-1]["note"] = ""
        summary = dict(rows=len(p), holdout_share=float(held.mean()), final_rows_used_by_any_seed=int(len(np.unique(np.concatenate(finals)))),
                       final_rows_drawn=6 * 40000, mixed_label_share_same_flow_except_duration=float(mixed["size"].sum() / (~held).sum()))
        print(name, summary)
        for a in audit:
            if a["dataset"] == name:
                a.update(summary)
    pd.DataFrame(audit).drop(columns="note").to_csv(OUT / "dataset_audit.csv", index=False)
    pd.DataFrame(copies).to_csv(OUT / "duplicate_analysis.csv", index=False)


def seed_table():
    """Every seed-level number behind the paper's tables, in one long table."""
    clean, robust, g5 = (pd.read_csv(FINAL / f"final_{n}.csv") for n in ("clean", "robust", "g5"))
    parts = [clean.melt(["experiment", "seed", "model"], ["macro_f1", "attack_recall", "fpr", "precision", "roc_auc", "changed_by_sensor_error"], "metric").assign(study="final")]
    r = robust[robust.queries == 200].groupby(["experiment", "model", "strength", "seed"]).recall_after.min().reset_index()
    parts.append(r.assign(study="final", metric="recall_after_attack_" + r.strength.astype(str) + "x").rename(columns={"recall_after": "value"}).drop(columns="strength"))
    e = g5.melt(["experiment", "seed", "detector", "signal"], ["auroc", "flagged_wrong", "flagged_correct"], "metric")
    parts.append(e.assign(study="final", metric="error_" + e.signal + "_" + e.metric, model=e.detector)[["study", "experiment", "seed", "model", "metric", "value"]])
    c = ROOT / "results/xids/completion"
    a = pd.read_csv(c / "g1.csv").groupby(["experiment", "seed", "method"])[["macro_f1", "attack_recall", "fpr"]].mean().reset_index()
    parts.append(a.rename(columns={"method": "model"}).melt(["experiment", "seed", "model"], var_name="metric").assign(study="revised G1"))
    a = pd.read_csv(c / "g5.csv").rename(columns={"detector": "model"})
    parts.append(a.melt(["experiment", "seed", "model"], ["auroc", "flagged_wrong", "flagged_correct"], "metric").assign(study="revised G5"))
    a = pd.read_csv(c / "g6.csv").rename(columns={"detector": "model"})
    parts.append(a.melt(["experiment", "seed", "model"], ["time_saved", "errors_explained"], "metric").assign(study="revised G6"))
    a = pd.read_csv(c / "g8.csv").assign(model="chosen features", gain=lambda v: v.macro_f1 - v.macro_f1_all)
    parts.append(a.melt(["experiment", "seed", "model"], ["macro_f1", "macro_f1_all", "gain", "ci_low"], "metric").assign(study="revised G8"))
    a = pd.read_csv(c / "g11.csv").assign(experiment=lambda v: v.source + ">" + v.target)
    parts.append(a.melt(["experiment", "seed", "model"], ["macro_f1", "attack_recall", "fpr"], "metric").assign(study="revised G11"))
    t = pd.concat(parts)[["study", "experiment", "seed", "model", "metric", "value"]]
    t.to_csv(OUT / "seed_results.csv", index=False)
    return t


def criteria(t):
    """Every pass or fail judged again from the seed table, with limits typed from the two protocol files."""
    mean = t.groupby(["study", "experiment", "model", "metric"]).value.mean()
    worst = t.groupby(["study", "metric"]).value
    old = pd.read_csv(FINAL / "verdict.csv")
    out = []

    def add(gap, item, value, ok, reported):
        out.append(dict(gap=gap, item=item, value=value, passed=bool(ok), reported_value=reported[0], reported_pass=bool(reported[1]),
                        agrees=bool(ok) == bool(reported[1]) and abs(value - reported[0]) < 1e-9))

    look = lambda text: tuple(old[old.item == text][["actual", "passed"]].iloc[0])
    for e in ("E01", "E02", "E03", "E04"):
        for m in ("lightgbm", "net_full"):
            f = lambda k: mean["final", e, m, f"error_strength_{k}"]
            for text, v, ok in ((f"{e} {m}: wrong decisions flagged", f("flagged_wrong"), f("flagged_wrong") >= .8),
                                (f"{e} {m}: correct decisions flagged", f("flagged_correct"), f("flagged_correct") <= .2),
                                (f"{e} {m}: error-detection AUROC", f("auroc"), f("auroc") >= .8)):
                add("G5", text, v, ok, look(text))
    f1 = lambda e, m: mean["final", e, m, "macro_f1"]
    for e in ("E01", "E02"):
        v = mean["final", e, "adv_atk_pair", "recall_after_attack_5.0x"]
        text = f"{e} adv_atk_pair: recall after the strongest attack"
        add("G9", text, v, v >= .7, look(text))
        v, text = f1(e, "net_full") - f1(e, "adv_atk_pair"), f"{e} adv_atk_pair: macro-F1 drop from net_full"
        add("G9", text, v, v <= .01, look(text))
        v, text = f1(e, "net_base") - f1(e, "within_long"), f"{e} within_long: macro-F1 loss from net_base"
        add("G11", text, v, v <= .01, look(text))
    for e in ("E03", "E04"):
        v, text = f1(e, "within_long") - f1(e, "net_base"), f"{e} within_long: macro-F1 gain over net_base"
        add("G11", text, v, v >= .01, look(text))
    new = pd.read_csv(ROOT / "results/xids/completion/verdict.csv")
    look = lambda gap, text: tuple(new[(new.gap == gap) & (new.check == text)][["value", "met"]].iloc[0])
    pooled = t[(t.study == "revised G1") & (t.model == "pooled")].groupby("metric").value
    v = pooled.min()["attack_recall"]
    add("G1 revised", "lowest recall of 12 runs", v, v >= .8, look("G1", "lowest recall of 12 runs"))
    v = pooled.max()["fpr"]
    add("G1 revised", "highest false alarm rate of 12 runs", v, v <= .05, look("G1", "highest false alarm rate of 12 runs"))
    for e in ("E01", "E02"):
        for m in ("lightgbm", "net_full"):
            for k in ("auroc", "flagged_wrong", "flagged_correct"):
                v = mean["revised G5", e, m, k]
                add("G5 revised", f"{e} {m}: {k}", v, v <= .2 if k == "flagged_correct" else v >= .8, look("G5", f"{e} {m}: {k}"))
    low = worst.min()
    add("G6 revised", "smallest time saved", low["revised G6", "time_saved"], low["revised G6", "time_saved"] >= .5, look("G6", "smallest time saved of 24 runs"))
    add("G6 revised", "smallest share of errors explained", low["revised G6", "errors_explained"], low["revised G6", "errors_explained"] >= .8,
        look("G6", "smallest share of errors explained of 24 runs"))
    v = float((t[(t.study == "revised G8") & (t.metric == "ci_low")].value > 0).sum())
    add("G8 revised", "runs clearly better than all features", v, v == 12, look("G8", "runs clearly better than all features"))
    f1 = lambda e, m: mean["revised G11", e, m, "macro_f1"]
    for e in ("cic>cic", "unsw>unsw", "cic>unsw", "unsw>cic"):
        v, cross = f1(e, "candidate") - f1(e, "net_base"), e in ("cic>unsw", "unsw>cic")
        text = e.replace(">", " to ")
        add("G11 revised", f"{text}: change from net_base", v, v >= (.01 if cross else -.01), look("G11", f"{text}: macro-F1 change from net_base"))
        if cross:
            v = f1(e, "candidate") - f1(e, "control")
            add("G11 revised", f"{text}: above the control", v, v > 0, look("G11", f"{text}: macro-F1 above the control"))
    r = pd.DataFrame(out)
    r.to_csv(OUT / "criteria_check.csv", index=False)
    return r


def check():
    f = feature_contract()
    print(f[["feature", "formula_verified", "cic_missing", "unsw_missing", "cic_auc_open_flows", "unsw_auc_open_flows", "same_direction"]].round(3).to_string())
    splits_and_copies()
    c = criteria(seed_table())
    print(c.groupby("gap")[["agrees", "passed"]].agg(["sum", "size"]).to_string())
    print(c[~c.agrees].to_string())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    dict(build=build, refit=refit, one_thread=one_thread, check=check)[sys.argv[1]]()
