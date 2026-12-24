"""Gap 2 with a working V signal, scored only after all outputs are locked (Gap 7).

    python scripts/run_phase1_gap2.py --cohort cic|unsw|ton     # IP bytes and protocol per frozen row
    python scripts/run_phase1_gap2.py --fit --seed 11           # one process per seed; labels sealed
    python scripts/run_phase1_gap2.py --lock
    python scripts/run_phase1_gap2.py --score
The fusion method is the unchanged one from remediate_gap2_fusion.py. Only V is new.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.ip_bytes import cic_ip_bytes, ton_ip_bytes, unsw_ip_bytes  # noqa: E402
from src.defense.size_consistency import SizeConsistency  # noqa: E402
from src.utils.label_vault import SealedLabels, assert_disjoint, write_lock  # noqa: E402

OUT = ROOT / "results/phase1_open_gaps/gap2"
COHORTS = OUT / "cohorts"
SCORES = OUT / "scores"
ALIGN = ROOT / "results/foundation/alignment"
CACHE = ROOT / "results/v3/gap1/cache"
PRIMITIVES = ["flow_duration_s", "fwd_packets", "bwd_packets"]
PROTOCOL = {"tcp": 6, "udp": 17, "icmp": 1}
SEEDS = (11, 22, 42)
# E1 and E3 use an older CIC sample than the other directions
CIC_SAMPLES = {"cic_sealed": "769ef228d5774c05eea3ecc1b9f362c0252ae88a997192ed502b80feed9cf1de",
               "cic": "867e7e74eb4d929895d4ea368a5116ba281e765573fc5bb0e76c0040bd4546fb"}


def rules():
    return yaml.safe_load((ROOT / "configs/phase1_open_gaps.yaml").read_text(encoding="utf-8"))["v_signal"]


def save_cohort(name, frame, alignment):
    """Order rows as in the frozen cohort. Row identity is checked again against the model inputs in --fit."""
    frame = frame.sort_values("cache_position")
    assert np.array_equal(frame.cache_position, np.arange(len(alignment))), name
    COHORTS.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(COHORTS / f"{name}.parquet", index=False)
    print(name, len(frame), "convertible bytes", round(float(frame.fwd_ip_bytes.notna().mean()), 4), flush=True)


def build_cohort(kind):
    keep = PRIMITIVES + ["fwd_ip_bytes", "bwd_ip_bytes", "protocol", "cache_position", "row_id"]
    if kind == "cic":
        names = {"Flow Duration": "flow_duration_s", "Total Fwd Packets": "fwd_packets",
                 "Total Backward Packets": "bwd_packets", "Total Length of Fwd Packets": "fwd_payload",
                 "Total Length of Bwd Packets": "bwd_payload", "Fwd Header Length": "fwd_header",
                 "Bwd Header Length": "bwd_header"}
        samples = {k: pd.read_parquet(ALIGN / f"{v}_protocol.parquet") for k, v in CIC_SAMPLES.items()}
        parts = {k: [] for k in samples}
        with zipfile.ZipFile(ROOT / "Data_sets/CIC-IDS2017.zip") as z:
            for member in [n for n in z.namelist() if n.endswith(".csv")]:
                a = pd.read_csv(z.open(member), usecols=lambda c: c.strip() in names)
                a.columns = [names[c.strip()] for c in a.columns]
                for k, s in samples.items():
                    s = s[s.member.eq(member.split("/")[-1])]
                    q = a.iloc[s.original_row].reset_index(drop=True)
                    q["flow_duration_s"] *= 1e-6
                    q["protocol"], q["cache_position"] = s.protocol.to_numpy(), s.cache_position.to_numpy()
                    q["row_id"] = "cic:" + member.split("/")[-1] + ":" + s.original_row.astype(str).to_numpy()
                    for side in ("fwd", "bwd"):
                        q[side + "_ip_bytes"] = cic_ip_bytes(q[side + "_payload"], q[side + "_packets"],
                                                             q[side + "_header"], q.protocol)
                    parts[k].append(q[keep])
        for k, s in samples.items():
            save_cohort(k, pd.concat(parts[k]), s)
        return
    if kind == "unsw":
        members = json.loads((ROOT / "results/final_gap_resolution_v9/unsw_members.json").read_text())
        for name, suffix in (("unsw_src", "UNSW_NB15_training-set.csv"), ("unsw_tgt", "UNSW_NB15_testing-set.csv")):
            s = pd.read_parquet(ALIGN / f"{name}_protocol.parquet")
            (m,) = [x for x in members if x["verified"] and x["member"].endswith(suffix)]
            with (ROOT / "Data_sets/UNSW-NB15.zip").open("rb") as f:
                f.seek(m["offset"])
                a = pd.read_csv(io.BytesIO(f.read(m["bytes"])), encoding="utf-8-sig",
                                usecols=["dur", "spkts", "dpkts", "sbytes", "dbytes"])
            q = a.iloc[s.original_row].reset_index(drop=True).rename(
                columns={"dur": "flow_duration_s", "spkts": "fwd_packets", "dpkts": "bwd_packets"})
            q["protocol"] = s.proto.str.lower().map(PROTOCOL).fillna(0).astype(int).to_numpy()
            q["cache_position"] = s.cache_position.to_numpy()
            q["row_id"] = f"{suffix}:" + s.original_row.astype(str).to_numpy()
            q["fwd_ip_bytes"], q["bwd_ip_bytes"] = (unsw_ip_bytes(q[c], q.protocol) for c in ("sbytes", "dbytes"))
            save_cohort(name, q[keep], s)
        return
    s = pd.read_parquet(ALIGN / "ton_protocol.parquet")
    use = ["duration", "src_pkts", "dst_pkts", "src_ip_bytes", "dst_ip_bytes"]
    parts = []
    with zipfile.ZipFile(ROOT / "Data_sets/ToN-IoT-Processed-Network.zip") as z:
        for member in [n for n in z.namelist() if n.endswith(".csv")]:
            part = s[s.member.eq(member.split("/")[-1])]
            if part.empty:
                continue
            q = pd.read_csv(z.open(member), usecols=use, encoding="utf-8-sig", low_memory=False)
            q = q.iloc[part.original_row].reset_index(drop=True).apply(pd.to_numeric, errors="coerce").rename(
                columns={"duration": "flow_duration_s", "src_pkts": "fwd_packets", "dst_pkts": "bwd_packets"})
            q["protocol"] = part.proto.str.lower().map(PROTOCOL).fillna(0).astype(int).to_numpy()
            q["cache_position"] = part.cache_position.to_numpy()
            q["row_id"] = "ton:" + member.split("/")[-1] + ":" + part.original_row.astype(str).to_numpy()
            q["fwd_ip_bytes"], q["bwd_ip_bytes"] = (ton_ip_bytes(q[c], q.protocol) for c in ("src_ip_bytes", "dst_ip_bytes"))
            parts.append(q[keep])
    save_cohort("ton", pd.concat(parts), s)


def cohort(name):
    return pd.read_parquet(COHORTS / f"{name}.parquet")


def cohort_names(exp):
    source = {"E1": "cic_sealed", "E2": "cic", "E3": "unsw_src", "E4": "unsw_src", "E5": "ton", "E6": "ton"}[exp]
    target = {"E1": "unsw_tgt", "E2": "ton", "E3": "cic_sealed", "E4": "ton", "E5": "cic", "E6": "unsw_tgt"}[exp]
    return source, target


def label_file(exp, seed):
    """Location of the target labels. They are not read here."""
    if exp in ("E1", "E3"):
        from src.evaluation.replay import sealed_runs
        run = ROOT / sealed_runs(ROOT)[(exp, seed)]["run_directory"]
        return SealedLabels(run / "evaluation_inputs.npz", "target_labels", f"{exp}_s{seed}")
    return SealedLabels(CACHE / f"{cohort_names(exp)[1]}_y.npy", None, f"{exp}_s{seed}")


def split_rows(exp, seed, bundle, cache={}):
    """Row positions of the source partitions, checked against the frozen bundle."""
    if exp in ("E1", "E3"):
        from src.evaluation.replay import sealed_runs
        folder = ROOT / sealed_runs(ROOT)[(exp, seed)]["run_directory"] / "processed"
        rows = {k: np.load(next(folder.glob(f"*_4way_{s}_idx.npy")))
                for k, s in (("train", "train"), ("calibration", "cal"), ("selection", "sel"))}
        return rows
    key = (cohort_names(exp)[0], seed)
    if key not in cache:
        from src.data.preprocessing import build_source_four_way, qualified_split_paths
        from results.v3.common_v3_loader import FEATURES_6
        x = pd.read_parquet(CACHE / f"{key[0]}.parquet")[FEATURES_6]
        tag = f"{exp}_{key[0].split('_')[0]}"
        with tempfile.TemporaryDirectory() as folder:
            build_source_four_way(x, np.load(CACHE / f"{key[0]}_y.npy"), FEATURES_6, [], seed=seed, train_size=0.6,
                                  cal_size=0.1, sel_size=0.1, save_dir=folder, tag=tag)
            paths = qualified_split_paths(folder, tag, seed)
            cache[key] = {k: np.load(paths[k]) for k in ("train", "calibration", "selection")}
    return cache[key]


def same_rows(raw, frame):
    a, b = raw[PRIMITIVES].to_numpy(float), frame[PRIMITIVES].to_numpy(float)
    if len(a) != len(b) or not np.isclose(a, b, rtol=1e-5, atol=1e-7).all():
        raise ValueError("Byte cohort does not match the frozen model input rows")


def v_inputs(frame):
    return (frame.protocol.to_numpy(), frame[["fwd_packets", "bwd_packets"]].to_numpy(float),
            frame[["fwd_ip_bytes", "bwd_ip_bytes"]].to_numpy(float))


def short_hash(labels):
    return hashlib.sha256(np.asarray(labels).astype(np.int8).tobytes()).hexdigest()


def fit(seed):
    from results.v3.common_v3_loader import iter_all_18_bundles
    from scripts.remediate_gap2_fusion import fuse_signals
    cfg = rules()
    SCORES.mkdir(parents=True, exist_ok=True)
    for exp, _, _, s, bundle, test in iter_all_18_bundles():
        if s != seed:
            continue
        system, selection = bundle["system"], bundle["s_val"]
        row_order = short_hash(test.y)  # proves later that the opened labels belong to these rows
        test = dataclasses.replace(test, y=label_file(exp, seed))  # from here on, touching y raises
        source, target = (cohort(n) for n in cohort_names(exp))
        rows = split_rows(exp, seed, bundle)
        train, chosen = source.iloc[rows["train"]], source.iloc[rows["selection"]]
        same_rows(bundle["s_train"].raw, train)
        same_rows(selection.raw, chosen)
        same_rows(test.raw, target)
        sizes = assert_disjoint(dict(source_train=train.row_id, source_selection=chosen.row_id,
                                     source_calibration=source.iloc[rows["calibration"]].row_id, target=target.row_id))
        model = SizeConsistency(cfg["packet_bins"], cfg["minimum_bin_rows"], cfg["size_tolerance"]).fit(*v_inputs(train))
        d_va, d_te = system.decide(selection.raw), system.decide(test.raw)
        sig_va = np.column_stack([d_va["U"], d_va["D"], model.score(*v_inputs(chosen))]).astype(float)
        sig_te = np.column_stack([d_te["U"], d_te["D"], model.score(*v_inputs(target))]).astype(float)
        err_va = (np.asarray(d_va["label"]).astype(int) != np.asarray(selection.y).astype(int)).astype(int)
        fused = fuse_signals(sig_va, err_va, sig_te, seed)
        info = dict(experiment=exp, seed=seed, rows=sizes, row_order_sha256=row_order,
                    selected="best_single" if fused["fallback"] else fused["best_comb_name"],
                    best_single_on_source="UDV"[fused["best_single_idx"]],
                    weights_brier=[float(w) for w in fused["w_brier"]],
                    v_error_auroc_source=float(roc_auc_score(err_va, sig_va[:, 2])) if 0 < err_va.mean() < 1 else None)
        np.savez_compressed(SCORES / f"{exp}_s{seed}.npz", signals=sig_te, fusion=fused["final_te"],
                            equal=sig_te.mean(axis=1), predicted=np.asarray(d_te["label"]).astype(np.int8))
        (SCORES / f"{exp}_s{seed}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print("fitted", exp, seed, info["selected"], np.round(info["weights_brier"], 3), flush=True)


def runs():
    return [(e, s) for e in ("E1", "E2", "E3", "E4", "E5", "E6") for s in SEEDS]


def lock():
    outputs = [SCORES / f"{e}_s{s}.{x}" for e, s in runs() for x in ("npz", "json")]
    relative = [p.relative_to(ROOT) for p in outputs + [ROOT / "configs/phase1_open_gaps.yaml"]]
    write_lock(OUT / "lock.json", [label_file(e, s) for e, s in runs()], relative)
    print("locked", len(relative), "files")


def working(signals, cfg):
    """Judge V without labels: it must vary and must not copy U or D."""
    v = signals[:, 2]
    mode = float(np.unique(v, return_counts=True)[1].max() / len(v))
    rho = [abs(float(spearmanr(v, signals[:, j]).statistic)) if np.ptp(signals[:, j]) > 0 else 0.0 for j in (0, 1)]
    good = v.std() >= cfg["minimum_std"] and mode <= cfg["maximum_mode_share"] and max(rho) <= cfg["maximum_abs_spearman"]
    return dict(v_std=float(v.std()), v_mode_share=mode, v_saturated=float((v >= 0.999).mean()),
                abs_rho_U=rho[0], abs_rho_D=rho[1], v_works=bool(good))


def score():
    from results.v3.common_v3_loader import iter_all_18_bundles
    from scripts.remediate_gap2_fusion import compute_aurc
    from src.evaluation.remaining_gap_gate import evaluate_gap2, load_remaining_gap_config
    from src.evaluation.remaining_replay import provenance
    cfg, table, gate_rows = rules(), [], []
    origin = {(e, s): provenance(e, s, b) for e, _, _, s, b, _ in iter_all_18_bundles()}
    for exp, seed in runs():
        info = json.loads((SCORES / f"{exp}_s{seed}.json").read_text(encoding="utf-8"))
        with np.load(SCORES / f"{exp}_s{seed}.npz") as z:
            signals, fusion, equal, predicted = z["signals"], z["fusion"], z["equal"], z["predicted"]
        y = label_file(exp, seed).open(OUT / "lock.json").astype(int)
        if short_hash(y) != info["row_order_sha256"]:
            raise ValueError("Opened labels do not match the scored rows")
        wrong = (predicted != y).astype(int)
        aurc = {k: compute_aurc(wrong, v) for k, v in
                dict(U=signals[:, 0], D=signals[:, 1], V=signals[:, 2], fusion=fusion, equal=equal).items()}
        best = min(aurc[k] for k in "UDV")
        table.append(dict(experiment=exp, seed=seed, **{f"aurc_{k}": v for k, v in aurc.items()}, error_rate=float(wrong.mean()),
                          best_single=min("UDV", key=aurc.get), gain=(best - aurc["fusion"]) / best,
                          gain_equal_weight=(best - aurc["equal"]) / best,
                          v_error_auroc_source=info["v_error_auroc_source"],
                          v_error_auroc_target=float(roc_auc_score(wrong, signals[:, 2])),
                          selected=info["selected"], **working(signals, cfg)))
        for method, value in (("A1_U_only", signals[:, 0]), ("A2_D_only", signals[:, 1]),
                              ("A3_V_only", signals[:, 2]), ("A7_U_D_V", fusion)):
            gate_rows.append({**origin[exp, seed], "experiment": exp, "seed": seed, "method": method,
                              "aurc": compute_aurc(wrong, value), "collapse": bool(np.std(value) < 1e-8)})
    table = pd.DataFrame(table)
    table.to_csv(OUT / "summary.csv", index=False)
    registered = load_remaining_gap_config()["gap2"]
    gate = evaluate_gap2(pd.DataFrame(gate_rows), {**registered, "required_methods": ["A1_U_only", "A2_D_only", "A3_V_only", "A7_U_D_V"]})
    gate.update(v_signal=cfg["name"], v_working_runs=int(table.v_works.sum()), three_signals_active=bool(table.v_works.all()),
                v_best_single_runs=int((table.best_single == "V").sum()),
                v_beats_random_on_target_runs=int((table.v_error_auroc_target > 0.5).sum()),
                labels_opened_after_lock=True)
    if gate["status"] == "filled" and not gate["three_signals_active"]:
        gate.update(status="not_filled", reason="V does not work in every run")
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    print(table.round(3).to_string(index=False))
    print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["cic", "unsw", "ton"])
    for flag in ("--fit", "--lock", "--score"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    a = parser.parse_args()
    if a.cohort:
        build_cohort(a.cohort)
    elif a.fit and a.seed:
        fit(a.seed)
    elif a.lock:
        lock()
    elif a.score:
        score()
    else:
        parser.error("Choose --cohort, --fit --seed N, --lock or --score")
