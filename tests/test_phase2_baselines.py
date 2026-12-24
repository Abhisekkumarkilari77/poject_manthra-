import pandas as pd
import pytest

from scripts.run_phase2_baselines import _append_rows, _archive_fingerprint


def test_phase2_append_preserves_previous_result_rows(tmp_path):
    results = tmp_path / "baseline_results.csv"
    pd.DataFrame([{"experiment": "historical", "accuracy": 0.5}]).to_csv(
        results, index=False
    )

    _append_rows(results, [{"experiment": "new", "accuracy": 0.6}])

    saved = pd.read_csv(results)
    assert saved["experiment"].tolist() == ["historical", "new"]


def test_phase2_requires_a_valid_checksum_bearing_archive(tmp_path):
    archive = tmp_path / "existing.zip"
    archive.write_bytes(b"existing archive bytes")
    config = {"datasets": {"cic": {"dir": str(archive)}}}
    manifest = {
        "cic": {
            "status": "valid",
            "archive": str(archive),
            "bytes": archive.stat().st_size,
            "sha256": "a" * 64,
            "integrity_check": "crc_passed",
        }
    }

    fingerprint = _archive_fingerprint("cic", config, manifest)

    assert fingerprint["sha256"] == "a" * 64
    assert fingerprint["bytes"] == archive.stat().st_size

    manifest["cic"]["status"] = "incomplete"
    with pytest.raises(RuntimeError, match="not valid"):
        _archive_fingerprint("cic", config, manifest)
