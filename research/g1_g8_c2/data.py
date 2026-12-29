"""Labelled flow tables of the four external networks. usage: data.py nidd|iot23|toniot|hikari

Their one-time tests are finished. The user approved their use for training and method choice on 27 December 2026
(docs/G1_G8_PLAN_C2.md). Labels come from the public archives through the loaders of those tests, which are not changed.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts/external_iot23"), str(ROOT / "scripts/gap_round3"),
                str(ROOT / "scripts/narrow_hikari")]
BASE, DATA = ROOT / "results/final_gap_campaign", ROOT / "results/g1g8_v2/c2/data"
PRIMITIVES = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]
FOLDERS = dict(nidd="nidd_flows_20261225", iot23="iot23_flows_20261227", toniot="toniot_flows_20261227", hikari="hikari_flows_20261227")


def by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def labels(name, table):
    if name == "nidd":
        from src.xids.external import score
        return score.decode(by_path("nidd_run", ROOT / "scripts/external_nidd/run.py").nidd_labels(), table.first_record.to_numpy())
    if name == "iot23":
        from src.xids.external import iot23
        got = iot23.labels(ROOT / "Data_sets/IoT-23/iot_23_datasets_small.tar.gz", table[["capture", "uid"]])
    elif name == "toniot":
        import toniot
        got = toniot.labels(ROOT / "Data_sets/ToN-IoT-Processed-Network.zip", table[["capture", "uid"]])
    else:
        import hikari
        y = hikari.labels(ROOT / "Data_sets/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv.zip", table.uid.to_numpy())
        return y, np.where(y == 1, "attack", "-")
    return got.y.to_numpy(int), got.family.to_numpy(str)


def build(name):
    table = pd.read_parquet(BASE / FOLDERS[name] / "features.parquet")
    y, family = labels(name, table)
    family = np.where(y == 1, family, "-").astype("U64")
    p = table[PRIMITIVES].to_numpy(float)
    assert len(y) == len(table) and set(np.unique(y)) <= {0, 1} and np.isfinite(p).all() and (p >= 0).all()
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", p=p, y=y.astype(np.int8), family=family, group=table.group.to_numpy(np.uint64))
    audit = dict(flows=len(y), attacks=int(y.sum()), families=pd.Series(family[y == 1]).value_counts().to_dict(),
                 median={k: float(v) for k, v in zip(PRIMITIVES, np.median(p, axis=0))}, udp_share=float(p[:, 5].mean()))
    (DATA / f"{name}.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print(name, json.dumps(audit), flush=True)


if __name__ == "__main__":
    build(sys.argv[1])
