"""Gap 4 (matched measurement noise) and Gap 6 (explanation cost) on the 18 frozen CSV models.

    python scripts/run_phase_4_6.py --lock          # write the lock file first
    python scripts/run_phase_4_6.py --gap4
    python scripts/run_phase_4_6.py --gap6 --seed 11   # one process per seed
    python scripts/run_phase_4_6.py --summarize
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attacks.attack_evaluation import paired_robustness_metrics, recompute_derived  # noqa: E402
from src.defense.risk_fusion import calibrate_weights_and_tau  # noqa: E402

CONFIG = ROOT / "configs/phase_4_6.yaml"
OUT = ROOT / "results/phase_4_6"
LOSSES = {"balanced_loss": "balanced_accuracy_loss", "recall_loss": "attack_recall_loss",
          "fpr_gain": "fpr_increase"}


def config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def bundles(seed=None):
    from results.v3.common_v3_loader import iter_all_18_bundles
    for item in iter_all_18_bundles():
        if seed is None or item[3] == seed:
            yield item


def recalibrated_policy(system, selection):
    """Source-only trigger calibration with `hard` and `correct` in their proper places."""
    _, p, u, d, v, hard = system.signals(selection.raw)
    correct = (p >= system.cfg.threshold).astype(int) == selection.y
    fit = calibrate_weights_and_tau(u, d, v, hard=hard, correct=correct, s_val=selection,
                                    target_coverage=0.8, step=0.1)
    weights = tuple(float(w) for w in fit["weights"])
    return replace(system.cfg, weights=weights, tau=float(fit["tau"]), tau_e=float(fit["tau"]))


def lock():
    cfg = config()
    runs = {}
    for exp, source, target, seed, bundle, test in bundles():
        system = bundle["system"]
        policy = system.cfg
        if exp in cfg["trigger_recalibrated_runs"]:
            policy = recalibrated_policy(system, bundle["s_val"])
        model = hashlib.sha256()
        for part in (system.pre.inner if hasattr(system.pre, "inner") else system.pre,
                     system.clf, system.cal, system.dom):
            import joblib
            model.update(joblib.hash(part).encode())
        runs[f"{exp}_s{seed}"] = dict(
            source=source, target=target, model_hash=model.hexdigest(),
            threshold=policy.threshold, saved_tau=system.cfg.tau, saved_weights=list(system.cfg.weights),
            tau_e=policy.tau_e, tau=policy.tau, weights=list(policy.weights),
            test_labels_hash=hashlib.sha256(np.ascontiguousarray(test.y).tobytes()).hexdigest(),
        )
        print("locked", exp, seed, policy.weights, round(policy.tau_e, 4), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = dict(config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(), runs=runs)
    (OUT / "lock.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def locked(run):
    data = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    if data["config_sha256"] != hashlib.sha256(CONFIG.read_bytes()).hexdigest():
        raise ValueError("Config changed after locking")
    return data["runs"][run]


def add_noise(frame, condition, sd, step_probability, rng):
    """Perturb primitive measurements, then recompute every derived feature."""
    if condition not in ("small_noise", "packet_noise", "combined_noise"):
        raise ValueError(f"Unknown condition: {condition}")
    noisy = frame.copy()
    n = len(noisy)
    if condition in ("small_noise", "combined_noise"):
        noisy["flow_duration_s"] = (noisy["flow_duration_s"] * rng.normal(1, sd, n)).astype(np.float32)
    if condition in ("packet_noise", "combined_noise"):
        for column in ("fwd_packets", "bwd_packets"):
            old = noisy[column].to_numpy(dtype=float)
            step = rng.choice([-1, 0, 1], n, p=[step_probability / 2, 1 - step_probability, step_probability / 2])
            new = np.round(old * rng.normal(1, sd, n)) + step
            # a direction that had packets keeps at least one; an empty direction stays empty
            noisy[column] = np.where(old > 0, np.maximum(new, 1), 0).astype(np.float32)
    return recompute_derived(noisy)


def gap4():
    cfg = config()["gap4"]
    rows = []
    for exp, _, _, seed, bundle, test in bundles():
        system, policy = bundle["system"], locked(f"{exp}_s{seed}")
        violation, hard = system.val.score(test.raw)
        usable = ~hard & (violation == 0)
        for number, condition in enumerate(cfg["conditions"]):
            rng = np.random.default_rng([seed, number])
            ids = np.concatenate([rng.permutation(np.flatnonzero(usable & (test.y == c)))[:cfg["pairs_per_class"] * 3]
                                  for c in (0, 1)])
            clean = test.raw.iloc[ids]
            noisy = add_noise(clean, condition, cfg["relative_sd"], cfg["packet_step_probability"], rng)
            violation_n, hard_n = system.val.score(noisy)
            changed = (noisy[["flow_duration_s", "fwd_packets", "bwd_packets"]].to_numpy()
                       != clean[["flow_duration_s", "fwd_packets", "bwd_packets"]].to_numpy()).any(axis=1)
            good = ~hard_n & (violation_n == 0) & changed
            keep = np.concatenate([np.flatnonzero(good & (test.y[ids] == c))[:cfg["pairs_per_class"]]
                                   for c in (0, 1)])
            predict = lambda f: (system.signals(f)[1] >= policy["threshold"]).astype(int)
            m = paired_robustness_metrics(predict(clean.iloc[keep]), predict(noisy.iloc[keep]), test.y[ids[keep]])
            row = dict(experiment=exp, seed=seed, condition=condition, matched_pairs=len(keep),
                       paired=True, valid_only=True, clean_attack_recall=m["clean_attack_recall"],
                       degraded_attack_recall=m["degraded_attack_recall"],
                       prediction_consistency=m["prediction_consistency"])
            for key, name in LOSSES.items():
                row[key], row[key + "_ci95_upper"] = m[name], m[name + "_ci95_upper"]
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "gap4_quality.csv", index=False)
        print("gap4", exp, seed, flush=True)


def reuse_explain(explainer, matrix):
    """Explain each distinct row once and copy the result to identical rows."""
    unique, inverse = np.unique(matrix, axis=0, return_inverse=True)
    values = np.asarray(explainer.shap_values(unique, check_additivity=False))
    return values[inverse.ravel()], len(unique)


def positive_class(values):
    """SHAP returns [rows, features, classes] for forests; accept both layouts."""
    values = np.asarray(values)
    return values[..., 1] if values.ndim == 3 else values


def gap6(seed):
    import shap
    cfg = config()["gap6"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for exp, _, _, _, bundle, test in bundles(seed):
        system, saved = bundle["system"], locked(f"{exp}_s{seed}")
        system.cfg = replace(system.cfg, weights=tuple(saved["weights"]), tau=saved["tau"], tau_e=saved["tau_e"])
        ids = np.sort(np.random.default_rng(seed).choice(len(test.y), cfg["flows"], replace=False))
        raw = test.raw.iloc[ids]
        explainer = shap.TreeExplainer(system.clf)
        matrix = np.asarray(system.pre.transform(raw), dtype=np.float64)
        explainer.shap_values(matrix[:16], check_additivity=False)  # warm up
        times = {k: [] for k in ("screen_all", "screen_risk", "always", "always_reuse", "triggered_reuse")}
        difference = 0.0
        for repeat in range(cfg["repeats"]):
            start = time.perf_counter()
            system.cal.predict(system.clf.predict_proba(system.pre.transform(raw))[:, 1])
            times["screen_all"].append(time.perf_counter() - start)
            start = time.perf_counter()
            flagged = system.decide(raw)["explain"]
            times["screen_risk"].append(time.perf_counter() - start)
            output = {}
            order = ["always", "always_reuse", "triggered_reuse"]
            for method in order[repeat % 3:] + order[:repeat % 3]:  # rotate to spread drift
                start = time.perf_counter()
                if method == "always":
                    output[method] = explainer.shap_values(matrix, check_additivity=False)
                elif method == "always_reuse":
                    output[method], unique_all = reuse_explain(explainer, matrix)
                elif flagged.any():
                    output[method], unique_flagged = reuse_explain(explainer, matrix[flagged])
                else:
                    output[method], unique_flagged = None, 0
                times[method].append(time.perf_counter() - start)
            direct = positive_class(output["always"])
            difference = max(difference, float(np.abs(positive_class(output["always_reuse"]) - direct).max()))
            if flagged.any():
                got = positive_class(output["triggered_reuse"])
                assert len(got) == int(flagged.sum()), "every flagged flow must be explained"
                difference = max(difference, float(np.abs(got - direct[flagged]).max()))
        t = {k: float(np.median(v)) for k, v in times.items()}
        total_always = t["screen_all"] + t["always"]
        total_triggered = t["screen_risk"] + t["triggered_reuse"]
        rows.append(dict(
            experiment=exp, seed=seed, flows=len(ids), flagged=int(flagged.sum()),
            unique_flows=unique_all, unique_flagged=unique_flagged, max_shap_difference=difference,
            **{f"t_{k}_s": v for k, v in t.items()},
            shap_saving=1 - t["triggered_reuse"] / t["always"],
            total_saving=1 - total_triggered / total_always,
            reuse_only_saving=1 - t["always_reuse"] / t["always"],
            trigger_extra_saving=1 - t["triggered_reuse"] / t["always_reuse"],
        ))
        pd.DataFrame(rows).to_csv(OUT / f"gap6_s{seed}.csv", index=False)
        print("gap6", exp, seed, {k: round(rows[-1][k], 3) for k in ("shap_saving", "total_saving")}, flush=True)


def gate4(frame, cfg):
    expected = {(e, s, c) for e in ("E1", "E2", "E3", "E4", "E5", "E6") for s in (11, 22, 42)
                for c in cfg["conditions"]}
    keys = list(zip(frame.experiment, frame.seed, frame.condition))
    if set(keys) != expected or len(keys) != len(expected) or (frame.matched_pairs < cfg["minimum_matched_pairs"]).any():
        return dict(gap=4, status="blocked", reason="incomplete grid or too few matched pairs")
    upper = frame[[k + "_ci95_upper" for k in LOSSES]]
    failing = frame[~(upper <= cfg["margin"]).all(axis=1)]
    clean = frame.drop_duplicates(["experiment", "seed"])
    return dict(
        gap=4, status="filled" if failing.empty else "not_filled", checks=len(frame),
        passing_checks=len(frame) - len(failing),
        passing_by_condition={c: int(((frame.condition == c) & ~frame.index.isin(failing.index)).sum())
                              for c in cfg["conditions"]},
        maximum_upper_bound={k: float(frame[k + "_ci95_upper"].max()) for k in LOSSES},
        runs_with_useful_clean_recall=int((clean.clean_attack_recall >= cfg["useful_clean_recall"]).sum()),
    )


def gate6(frame, cfg):
    if len(frame) != 18 or frame.duplicated(["experiment", "seed"]).any():
        return dict(gap=6, status="blocked", reason="incomplete run grid")
    fidelity = bool((frame.max_shap_difference <= cfg["maximum_difference"]).all())
    saved = (frame[["shap_saving", "total_saving"]] >= cfg["minimum_saving"]).all(axis=1)
    return dict(
        gap=6, status="filled" if fidelity and saved.all() else "not_filled",
        fidelity_verified=fidelity, passing_runs=int(saved.sum()),
        minimum_shap_saving=float(frame.shap_saving.min()), minimum_total_saving=float(frame.total_saving.min()),
        mean_total_saving=float(frame.total_saving.mean()),
        runs_where_trigger_itself_saves_10pct=int((frame.trigger_extra_saving >= cfg["minimum_saving"]).sum()),
        runs_where_reuse_alone_saves_10pct=int((frame.reuse_only_saving >= cfg["minimum_saving"]).sum()),
    )


def summarize():
    cfg = config()
    g4 = gate4(pd.read_csv(OUT / "gap4_quality.csv"), cfg["gap4"])
    frame = pd.concat([pd.read_csv(OUT / f"gap6_s{s}.csv") for s in cfg["seeds"]], ignore_index=True)
    frame.to_csv(OUT / "gap6_cost.csv", index=False)
    g6 = gate6(frame, cfg["gap6"])
    (OUT / "gap4_gate.json").write_text(json.dumps(g4, indent=2), encoding="utf-8")
    (OUT / "gap6_gate.json").write_text(json.dumps(g6, indent=2), encoding="utf-8")
    print(json.dumps(dict(gap4=g4, gap6=g6), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("--lock", "--gap4", "--gap6", "--summarize"):
        parser.add_argument(flag, action="store_true")
    parser.add_argument("--seed", type=int, choices=[11, 22, 42])
    args = parser.parse_args()
    if args.lock:
        lock()
    elif args.gap4:
        gap4()
    elif args.gap6 and args.seed:
        gap6(args.seed)
    elif args.summarize:
        summarize()
    else:
        parser.error("Use --lock, --gap4, --gap6 --seed N or --summarize")
