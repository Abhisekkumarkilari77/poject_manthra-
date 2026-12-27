import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/narrow_hikari"))
import hikari  # noqa: E402

HEADER = ",".join([*hikari.COLUMNS, "traffic_category", "Label"]) + "\n"


def row(duration, header_min, flags, label, host="10.0.0.1"):
    # originh, duration, packets 2/1, header totals, header minima, payload 1000/500, SYN, ACK
    return f"{host},{duration},2,1,{2 * header_min},{header_min},{header_min},{header_min},1000,500,{flags},{flags},SECRET,{label}\n"


def archive(tmp_path, rows):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a.csv", HEADER + "".join(rows))
    return path


def test_extract_rebuilds_ip_bytes_and_protocol(tmp_path):
    path = archive(tmp_path, [row(1.0, 32, 1, 0), row(2.0, 8, 0, 1), row(3.0, 20, 0, 0), row(4.0, 32, 1, 0, "fe80::1")])
    table, counts = hikari.extract(path)
    assert table.uid.tolist() == [0, 1, 3] and counts["other_protocol"] == 1
    assert table.is_udp.tolist() == [0, 1, 0]
    assert table.fwd_bytes.tolist() == [1000 + 64 + 40, 1000 + 16 + 40, 1000 + 64 + 80]
    assert "Label" not in table


def test_labels_returns_asked_rows_in_order(tmp_path):
    path = archive(tmp_path, [row(1.0, 32, 1, 0), row(2.0, 8, 0, 1), row(3.0, 32, 1, 0)])
    assert hikari.labels(path, __import__("numpy").array([2, 1])).tolist() == [0, 1]
