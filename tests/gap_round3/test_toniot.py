import io
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/gap_round3"))
import toniot  # noqa: E402

HEADER = "ts,proto,duration,src_pkts,src_ip_bytes,dst_pkts,dst_ip_bytes,label,type\n"


def archive(tmp_path, rows):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        for number in (1, 2):
            z.writestr(f"d/Network_dataset_{number}.csv", HEADER + "".join(rows[number]))
    return path


def rows(n, label, kind):
    return [f"{100 + i},tcp,{i}.5,2,120,1,60,{label},{kind}\n" for i in range(n)]


def test_extract_caps_each_file_and_skips_other_protocols(tmp_path):
    path = archive(tmp_path, {1: rows(30, 0, "normal") + ["1,icmp,1,1,50,0,0,1,SECRET\n"], 2: rows(3, 1, "ddos")})
    table, usable = toniot.extract(path, size=10)
    assert usable == {"Network_dataset_1.csv": 30, "Network_dataset_2.csv": 3}
    assert (table.capture == "Network_dataset_1.csv").sum() == 10
    assert "label" not in table and "family" not in table
    assert table.ts.is_monotonic_increasing


def test_labels_returns_asked_rows_in_order(tmp_path):
    path = archive(tmp_path, {1: rows(5, 0, "normal"), 2: rows(5, 1, "ddos")})
    table, _ = toniot.extract(path, size=100)
    got = toniot.labels(path, table.iloc[::-1])
    assert got.y.tolist() == [int(c.endswith("_2.csv")) for c in table.capture.iloc[::-1]]
    assert set(got.family) == {"-", "ddos"}
