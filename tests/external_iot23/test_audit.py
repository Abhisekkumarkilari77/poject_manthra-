import importlib.util
import io
import json
import tarfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("iot23_audit", Path(__file__).resolve().parents[2] / "scripts/external_iot23/audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

FIELDS = "ts uid id.orig_h id.orig_p id.resp_h id.resp_p proto service duration orig_bytes resp_bytes conn_state local_orig local_resp missed_bytes history orig_pkts orig_ip_bytes resp_pkts resp_ip_bytes tunnel_parents label detailed-label".split()


def row(ts, proto="tcp", duration="1.0", op="2", ob="100", rp="0", rb="0"):
    values = [ts, "u", "a", "1", "b", "2", proto, "-", duration, "0", "0", "S0", "-", "-", "0", "S", op, ob, rp, rb]
    return "\t".join(values) + "\t(empty)   Secret   -\n"


def test_counts_cleaning_and_copy_limit(tmp_path):
    log = "#separator \\x09\n#fields\t" + "\t".join(FIELDS) + "\n" + "".join(
        [row("100.0") for _ in range(30)] + [row("200.0", "udp", "-", ob="10"), row("300.0", "icmp"), row("400.0", op="0", ob="0")]) + "#close\n"
    path = tmp_path / "a.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name in ("x/CTU-1/bro/conn.log.labeled", "x/CTU-2/bro/conn.log.labeled"):
            info = tarfile.TarInfo(name)
            info.size = len(log.encode())
            tar.addfile(info, io.BytesIO(log.encode()))
    audit.audit(path, tmp_path / "out.json")
    result = json.loads((tmp_path / "out.json").read_text())
    first = result["captures"][0]
    assert [first[k] for k in ("rows", "usable", "other_protocol", "invalid", "no_duration", "udp", "bytes_below_headers")] == [33, 31, 1, 1, 1, 1, 1]
    assert (first["signatures"], first["kept"], first["ts_min"], first["ts_max"]) == (2, 21, 100.0, 400.0)
    assert (result["signatures"], result["kept"]) == (2, 22)  # tcp flows of both captures share one limit of 20; the udp flow occurs twice
    assert "Secret" not in (tmp_path / "out.json").read_text()


def test_only_traffic_columns_are_parsed():
    log = ("#fields\t" + "\t".join(FIELDS) + "\n" + row("1.0")).encode()
    assert list(next(audit.read_log(io.BytesIO(log))).columns) == audit.WANT
