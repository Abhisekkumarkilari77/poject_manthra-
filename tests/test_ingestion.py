import io
import shutil
import subprocess
import zipfile

import pytest

from src.data.ingestion import audit_archive, load_dataset
from src.data.validation import run_quality_checks


class _NonSeekableBuffer:
    def __init__(self):
        self.buffer = io.BytesIO()

    def write(self, data):
        return self.buffer.write(data)

    def tell(self):
        return self.buffer.tell()

    def seekable(self):
        return False

    def flush(self):
        pass

    def close(self):
        pass


def test_load_dataset_streams_selected_zip_members_without_extracting(tmp_path):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "dataset/flows.csv",
            " feature ,label\n1,0\n2,1\n3,0\n",
        )
        zf.writestr("other/ignored.csv", "unused\n99\n")

    df = load_dataset(
        archive,
        usecols=["feature", "label"],
        chunksize=2,
        members=["dataset/*.csv"],
    )

    assert df[["feature", "label"]].values.tolist() == [[1, 0], [2, 1], [3, 0]]
    assert df["__source_file"].unique().tolist() == ["flows.csv"]
    assert df.attrs["ingestion"]["rows_seen_by_member"] == {"dataset/flows.csv": 3}
    assert df.attrs["ingestion"]["sampled_rows_by_member"] == {"dataset/flows.csv": 3}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["source.zip"]


def test_max_rows_samples_across_all_zip_members(tmp_path):
    archive = tmp_path / "multiple-members.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("first.csv", "value\n" + "\n".join(str(i) for i in range(100)))
        zf.writestr("second.csv", "value\n" + "\n".join(str(i) for i in range(100, 200)))

    df = load_dataset(archive, chunksize=100, max_rows=50, seed=7)

    assert len(df) == 50
    assert set(df["__source_file"]) == {"first.csv", "second.csv"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["multiple-members.zip"]


def test_source_row_provenance_preserves_seeded_sample_and_original_rows(tmp_path):
    archive = tmp_path / "source-row.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "first.csv",
            "value,label\n" + "\n".join(f"{i},0" for i in range(100)),
        )
        zf.writestr(
            "second.csv",
            "value,label\n" + "\n".join(f"{i},1" for i in range(100, 200)),
        )

    baseline = load_dataset(archive, chunksize=17, max_rows=50, seed=7)
    with_rows = load_dataset(
        archive,
        chunksize=17,
        max_rows=50,
        seed=7,
        include_source_row=True,
    )

    assert baseline[["value", "__source_member"]].equals(
        with_rows[["value", "__source_member"]]
    )
    expected_rows = with_rows["value"].astype(int) % 100
    assert with_rows["__source_row_number"].tolist() == expected_rows.tolist()
    assert not with_rows.duplicated(["__source_member", "__source_row_number"]).any()


def test_archive_audit_reports_crc_and_selected_csv_members(tmp_path):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset/flows.csv", "feature,label\n1,0\n")
        zf.writestr("other/ignored.csv", "feature,label\n2,1\n")

    report = audit_archive(archive, members=["dataset/*.csv"])

    assert report["status"] == "valid"
    assert report["integrity_check"] == "crc_passed"
    assert report["member_count"] == 2
    assert report["selected_csv_members"] == ["dataset/flows.csv"]
    assert len(report["sha256"]) == 64


def test_archive_audit_marks_truncated_zip_incomplete(tmp_path):
    archive = tmp_path / "truncated.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("flows.csv", "feature,label\n1,0\n")
    archive.write_bytes(archive.read_bytes()[:-20])

    report = audit_archive(archive)

    assert report["status"] == "incomplete"
    assert report["integrity_check"] == "central_directory_unreadable"


def test_archive_audit_blocks_missing_configured_members(tmp_path):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("actual/flows.csv", "feature,label\n1,0\n")

    report = audit_archive(archive, members=["expected/*.csv"])

    assert report["status"] == "missing_expected_members"
    assert report["missing_csv_patterns"] == ["expected/*.csv"]


def test_quality_report_labels_bounded_ingestion_as_sample(tmp_path):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("flows.csv", "feature,label\n1,0\n2,1\n3,0\n")
    df = load_dataset(archive, max_rows=2, seed=3)

    report = run_quality_checks(df, "label", "sample", tmp_path)

    assert report["audit_scope"] == "sample"
    assert report["rows_returned"] == 2
    assert report["rows_scanned_by_member"] == {"flows.csv": 3}


def test_load_dataset_streams_stored_data_descriptor_zip_without_extracting(tmp_path):
    tar_command = shutil.which("bsdtar") or shutil.which("tar")
    if not tar_command:
        pytest.skip("bsdtar or tar is required for stored streaming ZIP archives.")

    sink = _NonSeekableBuffer()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("dataset/flows.csv", "duration,label\n1.5,0\n2.5,1\n")

    archive = tmp_path / "streamed.zip"
    archive.write_bytes(sink.buffer.getvalue())
    listing = subprocess.run(
        [tar_command, "-tf", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if listing.returncode != 0:
        pytest.skip("The available tar command cannot read ZIP archives.")

    report = audit_archive(archive, members=["dataset/*.csv"])
    assert report["status"] == "valid"
    assert report["integrity_check"] == "stream_listing_passed"
    assert report["selected_csv_members"] == ["dataset/flows.csv"]

    df = load_dataset(
        archive,
        usecols=["duration", "label"],
        chunksize=1,
        members=["dataset/*.csv"],
    )

    assert df[["duration", "label"]].values.tolist() == [[1.5, 0.0], [2.5, 1.0]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["streamed.zip"]
