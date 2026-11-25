import io
import shutil
import subprocess
import zipfile

import pytest

from src.data.ingestion import load_dataset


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

    df = load_dataset(
        archive,
        usecols=["duration", "label"],
        chunksize=1,
        members=["dataset/*.csv"],
    )

    assert df[["duration", "label"]].values.tolist() == [[1.5, 0.0], [2.5, 1.0]]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["streamed.zip"]
