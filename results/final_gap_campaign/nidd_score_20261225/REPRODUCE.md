# Reproduce

Python 3.11. Files needed: `Data_sets/5G-NIDD/BTS1_BTS2_fields_preserved.zip` (SHA-256 in `configs/external_nidd/protocol.json`), the source pools and models listed in `configs/external_nidd/lock.json`, and `features.parquet` in `../nidd_flows_20261225/` (`src/xids/external/nidd.py`: `read`, `join`, `convert`).

    python -m pytest tests/external_nidd
    python scripts/external_nidd/run.py run

`run` refuses if a locked file changed or this results folder exists. A repeat is a check of the numbers, not a new test.
