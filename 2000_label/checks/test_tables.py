import zipfile

import numpy as np
import pandas as pd
import pytest

LABEL_MEMBERS = {"y", "family"}


class Guard:
    """An opened .npz that refuses to hand out labels."""

    def __init__(self, z):
        self.z, self.files = z, z.files

    def __getitem__(self, key):
        assert key not in LABEL_MEMBERS, f"a label array was read: {key}"
        return self.z[key]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.z.close()


@pytest.fixture
def no_labels(monkeypatch):
    from src.xids import final
    load, parquet = np.load, pd.read_parquet

    def boom(*a, **k):
        raise AssertionError("a label file was read")

    def read(path, *a, **k):
        assert "_family" not in str(path), "a family file was read"
        return parquet(path, *a, **k)

    def opened(p, *a, **k):
        if str(p).endswith(".npz"):
            return Guard(load(p, *a, **k))
        assert k.get("mmap_mode") == "r" or not str(p).endswith("_y.npy"), "a label file was read"
        return load(p, *a, **k)

    monkeypatch.setattr(np, "load", opened)
    monkeypatch.setattr(final, "dev_labels", boom)
    monkeypatch.setattr(pd, "read_parquet", read)


@pytest.mark.parametrize("name", ["cic", "unsw", "nidd", "iot23", "toniot", "hikari"])
def test_fake_opens_no_label_file(name, no_labels):
    import tables
    net = tables.load(name, fake=True)
    assert set(np.unique(net.y)) == {0, 1}
    assert set(net.family[net.y == 0]) == {"-"}
    width = 13 if name == "hikari" else 25
    assert tables.inputs(net, np.arange(10)).shape == (10, width)
    assert np.isfinite(tables.inputs(net, np.arange(1000))).all()
    if net.minute is not None:
        assert (np.diff(net.minute) >= 0).all()
    else:
        assert net.counts is None and net.sender is None
    assert len({len(v) for v in (net.p, net.y, net.family, net.group, net.row)}) == 1


@pytest.mark.parametrize("name", ["cic", "unsw"])
def test_sealed_rows_absent(name):
    import tables
    from src.xids import final
    assert not final.is_holdout(name)[tables.load(name, fake=True).row].any()


def test_join_checks_primitives():
    import tables
    p = np.arange(12.0).reshape(2, 6)
    y, family = np.array([0, 1, 1]), np.array(["Normal", "dos", "scan"])
    theirs = np.r_[p, p[:1]]
    got_y, got_family = tables.join(y, family, theirs, np.array([2, 1]), theirs[[2, 1]])
    assert got_y.tolist() == [1, 1] and got_family.tolist() == ["scan", "dos"]
    with pytest.raises(ValueError):
        tables.join(y, family, theirs, np.array([0, 1]), p[::-1])


def test_join_refuses_sealed_label():
    import tables
    with pytest.raises(ValueError):
        tables.join(np.array([0, -1]), np.array(["Normal", "dos"]), None, None, np.zeros((2, 6)))


def test_join_normal_family_is_dash():
    import tables
    _, family = tables.join(np.array([0, 1]), np.array(["Normal", "dos"]), None, None, np.zeros((2, 6)))
    assert family.tolist() == ["-", "dos"]


def test_source_rows_balance():
    import tables
    net = tables.load("iot23", fake=True)
    s = tables.source_rows(net, 11)
    assert s.x.shape == (2000, 25) and s.p.shape == (2000, 6) and s.check_x.shape == (1000, 25)
    assert (s.y == 1).sum() == 1000 and (s.y == 0).sum() == 1000
    assert len(np.unique(s.rows)) == 2000 and not set(s.rows) & set(s.check_rows)
    assert not net.y[s.check_rows].any()
    assert np.array_equal(tables.source_rows(net, 11).rows, s.rows)


def _header(path, member):
    """Shape of an array in an .npz, read without its values."""
    with zipfile.ZipFile(path) as z, z.open(member + ".npy") as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[0]


@pytest.mark.parametrize("name", ["cic", "unsw", "nidd", "iot23", "toniot", "hikari"])
def test_label_files_fit_the_tables(name, no_labels):
    """The real join is first used in phase 2, after this file is locked. Check the fit here without reading a label."""
    import tables
    net = tables.load(name, fake=True)
    if name in ("cic", "unsw"):
        import pyarrow.parquet as pq
        pool = tables.ROOT / "results/xids/data"
        y = np.load(pool / f"{name}_y.npy", mmap_mode="r").shape
        family = pq.ParquetFile(pool / f"{name}_family.parquet")
        assert "family" in family.schema.names and family.metadata.num_rows == y[0] > net.row.max()
        return
    path = tables.CONTEXT / "iot23_y.npz" if name == "iot23" else tables.C2 / f"{name}.npz"
    shapes = [_header(path, k) for k in ("y", "family")]
    assert shapes[0] == shapes[1]
    if name in ("nidd", "toniot"):
        theirs = np.load(path)["p"]
        assert np.array_equal(theirs[net.row], net.p)
    else:
        assert shapes[0] == (len(net.y),)
