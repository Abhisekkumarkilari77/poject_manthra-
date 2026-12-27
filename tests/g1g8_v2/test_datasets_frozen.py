"""The dataset list is closed (configs/g1g8_v2/datasets.json). Adding any data makes this test fail."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = json.loads((ROOT / "configs/g1g8_v2/datasets.json").read_text())
PARTIAL = (".tmp",)
pytestmark = pytest.mark.skipif(not (ROOT / "Data_sets").is_dir(), reason="no local data")


def test_no_new_entry_in_data_sets():
    found = {p.name for p in (ROOT / "Data_sets").iterdir()} - {"raw_v2"}
    assert found - set(ALLOWED["data_sets_entries"]) == set()


def test_no_unlisted_file_in_the_new_study_data():
    raw = ROOT / "Data_sets/raw_v2"
    found = {p.relative_to(raw).as_posix() for p in raw.rglob("*") if p.is_file() and p.suffix not in PARTIAL}
    assert found - set(ALLOWED["raw_v2_files"]) == set()
