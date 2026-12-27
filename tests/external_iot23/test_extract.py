import io
import tarfile

import pandas as pd

from src.xids.external import iot23

HEAD = "#fields\tts\tuid\tproto\tduration\torig_pkts\torig_ip_bytes\tresp_pkts\tresp_ip_bytes\ttunnel_parents   label   detailed-label\n"


def archive(tmp_path, rows):
    text = HEAD + "".join(f"{t}\t{u}\ttcp\t{d}\t2\t120\t1\t60\t-   {label}   {kind}\n" for t, u, d, label, kind in rows) + "#close\tx\n"
    path = tmp_path / "a.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo("root/Capture-1/bro/conn.log.labeled")
        info.size = len(text.encode())
        tar.addfile(info, io.BytesIO(text.encode()))
    return path


def test_extract_caps_copies_and_labels_follow_uids(tmp_path):
    rows = [(i, f"c{i}", 1, "Malicious", "Scan") for i in range(30)] + [(100 + i, f"d{i}", i + 2, "Benign", "-") for i in range(5)]
    path = archive(tmp_path, rows)
    table, usable = iot23.extract(path, size=100)
    assert usable == {"Capture-1": 35} and len(table) == 25  # 30 identical flows keep 20
    assert "y" not in table and "label" not in table
    got = iot23.labels(path, table)
    assert list(got.y) == [int(u.startswith("c")) for u in table.uid]
    assert set(got.family) == {"Scan", "-"}


def test_sample_does_not_depend_on_chunking():
    d = pd.DataFrame(dict(uid=[f"u{i}" for i in range(50)], priority=range(50), group=[i % 3 for i in range(50)]))
    whole = iot23.keep(None, d, 30)
    pieces = iot23.keep(iot23.keep(None, d.iloc[25:], 30), d.iloc[:25], 30)
    assert list(whole.uid) == list(pieces.uid)
