"""Memory-efficient dataset ingestion and SHA-256 manifest builder (Phase 3)."""

import datetime as dt
import fnmatch
import hashlib
import io
import json
import pathlib
import shutil
import struct
import subprocess
import zipfile
import numpy as np
import pandas as pd
from stream_unzip import stream_unzip


def sha256(path: str | pathlib.Path, chunk: int = 1 << 20) -> str:
    """Compute SHA-256 digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def build_manifest(
    raw_dir: str | pathlib.Path = "Data_sets",
    meta: dict | None = None,
    out: str | pathlib.Path = "results/reports/dataset_manifest.json",
) -> dict:
    """Build manifest.json recording provenance and SHA-256 hashes for raw datasets."""
    meta = meta or {}
    manifest = {}
    root = pathlib.Path(raw_dir)
    if root.exists():
        for archive in sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".zip"):
            manifest[archive.name] = {
                **meta.get(archive.name, {}),
                "files": [
                    {
                        "name": archive.name,
                        "bytes": archive.stat().st_size,
                        "sha256": sha256(archive),
                    }
                ],
                "manifest_created": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
        for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            files = sorted(p for p in ds_dir.rglob("*") if p.is_file())
            manifest[ds_dir.name] = {
                **meta.get(ds_dir.name, {}),
                "files": [
                    {
                        "name": str(p.relative_to(ds_dir)),
                        "bytes": p.stat().st_size,
                        "sha256": sha256(p),
                    }
                    for p in files
                ],
                "manifest_created": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
    out_p = pathlib.Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _downcast_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric dtypes to float32/int32 to cut memory footprint in half."""
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = df[c].astype(np.float32)
    for c in df.select_dtypes(include=["int64"]).columns:
        cmin, cmax = df[c].min(), df[c].max()
        if np.iinfo(np.int32).min <= cmin and cmax <= np.iinfo(np.int32).max:
            df[c] = df[c].astype(np.int32)
    return df


class _ChunkReader(io.RawIOBase):
    def __init__(self, chunks):
        self._chunks = iter(chunks)
        self._buffer = bytearray()
        self._finished = False

    def readable(self) -> bool:
        return True

    def readinto(self, target) -> int:
        while not self._buffer and not self._finished:
            try:
                self._buffer.extend(next(self._chunks))
            except StopIteration:
                self._finished = True
        size = min(len(self._buffer), len(target))
        target[:size] = self._buffer[:size]
        del self._buffer[:size]
        return size


class _TarProcessReader:
    def __init__(self, process: subprocess.Popen):
        self._process = process

    def read(self, size: int = -1) -> bytes:
        if self._process.stdout is None:
            raise RuntimeError("Archive reader did not provide a data stream.")
        data = self._process.stdout.read(size)
        if not data and self._process.wait() != 0:
            raise RuntimeError("The system tar command failed while reading an archive member.")
        return data

    def close(self) -> None:
        if self._process.stdout is not None and not self._process.stdout.closed:
            self._process.stdout.close()
        if self._process.poll() is None:
            self._process.wait()


def dataset_source_exists(path: str | pathlib.Path) -> bool:
    """Return whether a dataset directory or ZIP source exists."""
    source = pathlib.Path(path)
    return source.is_dir() or (source.is_file() and source.suffix.lower() == ".zip")


def audit_archive(
    path: str | pathlib.Path,
    members: list[str] | None = None,
    compute_sha256: bool = True,
) -> dict:
    """Inspect an archive without extracting it and report structural integrity."""
    archive = pathlib.Path(path)
    report = {
        "archive": str(archive),
        "bytes": archive.stat().st_size if archive.is_file() else None,
        "format": "zip",
        "status": "missing",
        "integrity_check": "not_run",
        "member_count": 0,
        "csv_members": [],
        "selected_csv_members": [],
        "sha256": None,
        "error": None,
    }
    if not archive.is_file():
        report["error"] = "Configured archive does not exist."
        return report

    if compute_sha256:
        report["sha256"] = sha256(archive)

    names = []
    if _needs_tar_reader(archive):
        report["format"] = "streaming_zip"
        tar_command = shutil.which("bsdtar") or shutil.which("tar")
        if not tar_command:
            report["status"] = "unsupported"
            report["integrity_check"] = "unavailable"
            report["error"] = "The archive requires bsdtar or tar for inspection."
            return report
        listing = subprocess.run(
            [tar_command, "-tf", str(archive)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        names = listing.stdout.decode("utf-8", errors="replace").splitlines()
        report["status"] = "valid" if listing.returncode == 0 else "incomplete"
        report["integrity_check"] = (
            "stream_listing_passed" if listing.returncode == 0 else "stream_listing_failed"
        )
        if listing.returncode != 0:
            report["error"] = listing.stderr.decode(
                "utf-8", errors="replace"
            ).strip()[-2000:]
    else:
        try:
            with zipfile.ZipFile(archive) as zipped:
                infos = zipped.infolist()
                names = [info.filename for info in infos]
                corrupt_member = zipped.testzip()
            report["status"] = "valid" if corrupt_member is None else "corrupt"
            report["integrity_check"] = "crc_passed" if corrupt_member is None else "crc_failed"
            if corrupt_member is not None:
                report["error"] = f"CRC validation failed for member '{corrupt_member}'."
        except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
            report["status"] = "incomplete"
            report["integrity_check"] = "central_directory_unreadable"
            report["error"] = str(exc)

    report["member_count"] = len(names)
    report["csv_members"] = [
        name for name in names if name.lower().endswith(".csv")
    ]
    report["selected_csv_members"] = [
        name for name in report["csv_members"]
        if not members or any(fnmatch.fnmatchcase(name, pattern) for pattern in members)
    ]
    report["expected_csv_patterns"] = members or []
    report["missing_csv_patterns"] = [
        pattern
        for pattern in members or []
        if not any(
            fnmatch.fnmatchcase(name, pattern)
            for name in report["csv_members"]
        )
    ]
    if report["status"] == "valid" and (
        not report["selected_csv_members"] or report["missing_csv_patterns"]
    ):
        report["status"] = "missing_expected_members"
        report["error"] = (
            "No configured CSV members matched."
            if not report["selected_csv_members"]
            else "Configured CSV patterns did not all match archive members: "
            + ", ".join(report["missing_csv_patterns"])
        )
    return report


def _matches_member(name: str, patterns: list[str] | None) -> bool:
    return name.lower().endswith(".csv") and (
        not patterns or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
    )


def _needs_tar_reader(path: pathlib.Path) -> bool:
    with path.open("rb") as archive:
        header = archive.read(30)
    if len(header) < 30:
        return False
    signature, _, flags, compression, _, _, _, compressed_size, uncompressed_size, _, _ = (
        struct.unpack("<IHHHHHIIIHH", header)
    )
    return (
        signature == 0x04034B50
        and bool(flags & 0x08)
        and compression == 0
        and compressed_size == 0
        and uncompressed_size == 0
    )


def _iter_tar_csv_sources(ds_path: pathlib.Path, members: list[str] | None):
    tar_command = shutil.which("bsdtar") or shutil.which("tar")
    if not tar_command:
        raise RuntimeError(
            f"'{ds_path}' uses a streaming ZIP format that requires bsdtar or tar."
        )

    listing = subprocess.run(
        [tar_command, "-tf", str(ds_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if listing.returncode != 0:
        error = listing.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"Could not list archive '{ds_path}': {error}")

    selected = [
        name
        for name in listing.stdout.decode("utf-8", errors="replace").splitlines()
        if _matches_member(name, members)
    ]
    if not selected:
        filter_text = f" matching {members}" if members else ""
        raise FileNotFoundError(f"No CSV files found in '{ds_path}'{filter_text}.")

    for name in selected:
        process = subprocess.Popen(
            [tar_command, "-xOf", str(ds_path), name],
            stdout=subprocess.PIPE,
        )
        yield name, _TarProcessReader(process)


def _iter_csv_sources(ds_path: pathlib.Path, members: list[str] | None):
    if ds_path.is_dir():
        for path in sorted(ds_path.rglob("*.csv")):
            name = path.relative_to(ds_path).as_posix()
            if _matches_member(name, members):
                yield name, path.open("rb")
        return

    if not ds_path.is_file() or ds_path.suffix.lower() != ".zip":
        raise FileNotFoundError(
            f"Dataset source '{ds_path}' is not a directory or ZIP archive."
        )

    if _needs_tar_reader(ds_path):
        yield from _iter_tar_csv_sources(ds_path, members)
        return

    def archive_chunks():
        with ds_path.open("rb") as archive:
            while chunk := archive.read(1 << 20):
                yield chunk

    for member_name, _, chunks in stream_unzip(archive_chunks()):
        if isinstance(member_name, bytes):
            member_name = member_name.decode("utf-8", errors="replace")
        if not _matches_member(member_name, members):
            for _ in chunks:
                pass
            continue
        yield member_name, io.BufferedReader(_ChunkReader(chunks))


def load_dataset(
    ds_dir: str | pathlib.Path,
    usecols: list[str] | None = None,
    chunksize: int = 250_000,
    max_rows: int | None = None,
    seed: int = 42,
    members: list[str] | None = None,
    include_source_row: bool = False,
) -> pd.DataFrame:
    """Load CSV files from a directory or ZIP without extracting the archive.

    When requested, ``__source_row_number`` is the zero-based data-row offset
    within each CSV member. It is assigned before reservoir sampling.
    """
    ds_path = pathlib.Path(ds_dir)
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be a positive integer or None.")
    if not dataset_source_exists(ds_path):
        raise FileNotFoundError(
            f"Dataset source '{ds_dir}' does not exist. Add the configured CSV directory or ZIP archive."
        )

    usecols_norm = {c.strip() for c in usecols} if usecols is not None else None
    col_filter = (lambda c: c.strip() in usecols_norm) if usecols_norm is not None else None

    frames = []
    sampled = None
    sample_keys = np.empty(0, dtype=np.float64)
    rows_seen_by_member = {}
    rng = np.random.default_rng(seed)
    sources = _iter_csv_sources(ds_path, members)
    try:
        for name, source in sources:
            member_rows = 0
            try:
                for chunk in pd.read_csv(
                    source,
                    usecols=col_filter,
                    chunksize=chunksize,
                    low_memory=False,
                    encoding_errors="replace",
                ):
                    chunk.columns = chunk.columns.str.strip()
                    if include_source_row:
                        if "__source_row_number" in chunk.columns:
                            raise ValueError(
                                "Input CSV uses reserved column '__source_row_number'."
                            )
                        chunk["__source_row_number"] = np.arange(
                            member_rows,
                            member_rows + len(chunk),
                            dtype=np.int64,
                        )
                    chunk = _downcast_chunk(chunk)
                    member_rows += len(chunk)
                    chunk["__source_file"] = pathlib.PurePosixPath(name).name
                    chunk["__source_member"] = name
                    if max_rows is None:
                        frames.append(chunk)
                    else:
                        chunk_keys = rng.random(len(chunk))
                        if sampled is None:
                            candidate = chunk.reset_index(drop=True)
                            candidate_keys = chunk_keys
                        else:
                            candidate = pd.concat([sampled, chunk], ignore_index=True)
                            candidate_keys = np.concatenate([sample_keys, chunk_keys])
                        if len(candidate) > max_rows:
                            keep = np.argpartition(candidate_keys, max_rows - 1)[:max_rows]
                            sampled = candidate.iloc[keep].reset_index(drop=True)
                            sample_keys = candidate_keys[keep]
                        else:
                            sampled = candidate
                            sample_keys = candidate_keys
            finally:
                source.close()
                rows_seen_by_member[name] = member_rows
    finally:
        close = getattr(sources, "close", None)
        if close:
            close()

    if max_rows is None:
        if not frames:
            selected = f" matching {members}" if members else ""
            raise FileNotFoundError(f"No CSV files found in '{ds_dir}'{selected}.")
        df = pd.concat(frames, ignore_index=True)
    elif sampled is None or sampled.empty:
        selected = f" matching {members}" if members else ""
        raise FileNotFoundError(f"No CSV files found in '{ds_dir}'{selected}.")
    else:
        df = sampled
    sampled_by_member = (
        df["__source_member"].value_counts().to_dict()
        if "__source_member" in df.columns
        else {}
    )
    df.attrs["ingestion"] = {
        "seed": seed,
        "max_rows": max_rows,
        "rows_seen_by_member": rows_seen_by_member,
        "sampled_rows_by_member": {
            member: int(sampled_by_member.get(member, 0))
            for member in rows_seen_by_member
        },
    }
    return df
