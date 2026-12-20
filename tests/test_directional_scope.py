import pandas as pd

from scripts.run_gap_evidence import SUPPORTED_EXPERIMENTS, _recorded_archives
from scripts.run_pair import EXPERIMENTS
from src.data.preprocessing import FOUR_WAY_TAGS, qualified_split_paths
from src.utils.io import load_yaml


def test_all_six_experiments_use_the_documented_direction_map():
    expected = {
        "E1": ("cic", "unsw"),
        "E2": ("cic", "ton"),
        "E3": ("unsw", "cic"),
        "E4": ("unsw", "ton"),
        "E5": ("ton", "cic"),
        "E6": ("ton", "unsw"),
    }
    assert SUPPORTED_EXPERIMENTS == expected
    assert {key: EXPERIMENTS[key] for key in expected} == expected
    expected_tags = {f"{experiment}_{source}" for experiment, (source, _) in expected.items()}
    assert FOUR_WAY_TAGS == expected_tags
    for tag in expected_tags:
        assert set(qualified_split_paths("splits", tag, 11)) == {
            "train", "calibration", "selection", "final_validation", "preprocessor",
        }


def test_ton_runner_uses_only_crc_verified_processed_network_archive():
    datasets = load_yaml("configs/dataset_config.yaml")["datasets"]
    ton = datasets["ton"]
    assert ton["dir"] == "Data_sets/ToN-IoT-Processed-Network.zip"
    assert ton["integrity_key"] == "ToN-IoT-Network"

    raw_audit = pd.read_csv("results/dataset_audit/archive_integrity.csv")
    raw_ton = raw_audit[raw_audit.dataset_key == "ton"].iloc[0]
    assert raw_ton.status == "incomplete"
    assert raw_ton.integrity_check == "stream_listing_failed"

    processed_audit = pd.read_csv(ton["integrity_source"])
    processed = processed_audit[processed_audit.dataset == ton["integrity_key"]].iloc[0]
    assert processed.status == "valid"
    assert processed.total_members == processed.csv_members == 23

    hashes = pd.read_csv(ton["hash_source"])
    processed_hash = hashes[
        hashes.file_path.str.replace("\\", "/", regex=False) == ton["dir"]
    ].iloc[0]
    assert processed_hash.verification_status == "present"
    assert len(processed_hash.sha256) == 64

    record = _recorded_archives(
        load_yaml("configs/dataset_config.yaml"), ("ton",), synthetic=True
    )["ton"]
    assert record["integrity_check"] == "23_members_crc_passed"
    assert record["archive"] == ton["dir"]
    assert record["sha256"] == processed_hash.sha256
