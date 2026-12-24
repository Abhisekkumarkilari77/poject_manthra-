"""G8 test: zero-shot transfer with all features vs the features that do not flip direction.

    python scripts/run_xids_harmonize.py run --seed 11
    python scripts/run_xids_harmonize.py evaluate
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from run_xids_adapt import FEWSHOT, _split_pool_test  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.models import best_threshold, metrics  # noqa: E402

CONFIG = ROOT / "configs/xids_harmonize.yaml"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
OUT = FEWSHOT / "harmonize"


def use_config(path):
    global CFG, CONFIG, OUT
    CONFIG = Path(path)
    CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    OUT = FEWSHOT / ("harmonize" if CONFIG.stem == "xids_harmonize" else "harmonize_" + CONFIG.stem.replace("xids_harmonize_", ""))


def run(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, rows = data.config(), []
    for exp, (source, target) in CFG["directions"].items():
        fresh_rows = np.load(FEWSHOT / f"{target}_fresh_rows.npy")
        group = pd.read_parquet(data.POOL / f"{target}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        y_all = np.load(data.POOL / f"{target}_y.npy")
        flows_all = data.flows(target)
        _, test_rows = _split_pool_test(fresh_rows, group, seed, CFG["test_flows"])
        x_test, y_test = features(flows_all[test_rows]), y_all[test_rows]

        parts = data.partitions(source, seed)
        src_flows = data.flows(source)
        y_src = np.load(data.POOL / f"{source}_y.npy")
        x_tr = features(src_flows[parts["train"]])
        y_tr = y_src[parts["train"]]
        x_va = features(src_flows[parts["validation"]])
        y_va = y_src[parts["validation"]]

        for name, keep in [("unharmonized", np.arange(x_tr.shape[1])), ("harmonized", np.array(CFG["harmonized_features"]))]:
            rf = RandomForestClassifier(CFG["trees"], min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=2, random_state=seed)
            rf.fit(x_tr[:, keep], y_tr)
            thr = best_threshold(y_va, rf.predict_proba(x_va[:, keep])[:, 1])
            prob = rf.predict_proba(x_test[:, keep])[:, 1]
            pred = prob >= thr
            rng = np.random.default_rng([seed, 5])
            boots = [f1_score(y_test[i], pred[i], average="macro") for i in (rng.integers(0, len(y_test), len(y_test)) for _ in range(CFG["bootstrap"]))]
            rows.append(dict(experiment=exp, seed=seed, method=name, threshold=thr, boot_macro_f1=np.array(boots),
                             **metrics(y_test, prob, thr)))
            print(f"{exp} seed={seed} {name} macro_f1={rows[-1]['macro_f1']:.3f}", flush=True)

    out = pd.DataFrame(rows).drop(columns=["boot_macro_f1"])
    out.to_csv(OUT / f"harmonize_{seed}.csv", index=False)
    np.savez(OUT / f"boot_{seed}.npz", **{f"{r['experiment']}_{r['method']}": r["boot_macro_f1"] for r in rows})


def evaluate():
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("harmonize_*.csv"))], ignore_index=True)
    verdicts = []
    for exp in sorted(df.experiment.unique()):
        for seed in sorted(df.seed.unique()):
            boot = np.load(OUT / f"boot_{seed}.npz")
            h = df[(df.experiment == exp) & (df.seed == seed) & (df.method == "harmonized")].iloc[0]
            u = df[(df.experiment == exp) & (df.seed == seed) & (df.method == "unharmonized")].iloc[0]
            diff = boot[f"{exp}_harmonized"] - boot[f"{exp}_unharmonized"]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            verdicts.append(dict(experiment=exp, seed=seed, harmonized_f1=h.macro_f1, unharmonized_f1=u.macro_f1,
                                 diff=h.macro_f1 - u.macro_f1, ci_low=lo, ci_high=hi, passed=bool(lo > 0 and h.macro_f1 > u.macro_f1),
                                 harmonized_recall=h.attack_recall, unharmonized_recall=u.attack_recall))
    v = pd.DataFrame(verdicts)
    v.to_csv(OUT / "verdict.csv", index=False)
    print(v.round(3).to_string(index=False))
    print("OVERALL:", "PASS" if len(v) == 6 and v.passed.all() else "FAIL")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["run", "evaluate"])
    p.add_argument("--seed", type=int)
    p.add_argument("--config", default=str(CONFIG))
    a = p.parse_args()
    use_config(a.config)
    run(a.seed) if a.stage == "run" else evaluate()
