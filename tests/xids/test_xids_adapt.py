import numpy as np
import pytest
import yaml

from src.xids import data

CFG = yaml.safe_load((data.ROOT / "configs/xids_adapt.yaml").read_text(encoding="utf-8"))


def test_config_has_required_keys():
    for key in ("directions", "labelled_flows", "draws", "test_flows", "trees", "pass", "judged_at"):
        assert key in CFG, f"missing key: {key}"
    assert CFG["judged_at"] in CFG["labelled_flows"]


def test_fresh_rows_exclude_all_used():
    """Every fresh row's group must not appear in any seed's partitions."""
    cfg = data.config()
    for name in cfg["datasets"]:
        fresh_path = data.OUT / "fewshot" / f"{name}_fresh_rows.npy"
        if not fresh_path.exists():
            pytest.skip("run `fresh` first")
        rows = np.load(fresh_path)
        group = data.load_groups(name) if hasattr(data, "load_groups") else \
            __import__("pandas").read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        used = set()
        for seed in cfg["seeds"]:
            for part in data.partitions(name, seed).values():
                used.update(group[part].tolist())
        fresh_groups = set(group[rows].tolist())
        overlap = fresh_groups & used
        assert len(overlap) == 0, f"{name}: {len(overlap)} groups overlap with used partitions"


def test_pool_test_disjoint():
    """Pool and test groups must not overlap."""
    import sys
    sys.path.insert(0, str(data.ROOT))
    from scripts.run_xids_adapt import _split_pool_test
    cfg = data.config()
    for name in cfg["datasets"]:
        fresh_path = data.OUT / "fewshot" / f"{name}_fresh_rows.npy"
        if not fresh_path.exists():
            pytest.skip("run `fresh` first")
        rows = np.load(fresh_path)
        group = __import__("pandas").read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy(np.uint64)
        pool, test = _split_pool_test(rows, group, 11, 40000)
        pool_groups = set(group[pool].tolist())
        test_groups = set(group[test].tolist())
        assert len(pool_groups & test_groups) == 0, f"{name}: pool and test share groups"
        assert len(test) <= 40000


def test_draw_labels_balanced():
    from scripts.run_xids_adapt import _draw_labels
    rng = np.random.default_rng(42)
    pool = np.arange(1000)
    y = np.zeros(1000, int)
    y[800:] = 1
    drawn = _draw_labels(pool, y, 100, rng, balanced=True)
    assert len(drawn) == 100
    assert 40 <= y[drawn].sum() <= 60
