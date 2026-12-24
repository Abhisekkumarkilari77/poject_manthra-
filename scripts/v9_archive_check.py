"""Recheck archived releases in scratch with their original notebook exports."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from scripts.v9_integrity import OUT, ROOT, digest, save


def run():
    revision = subprocess.check_output(
        ["git", "rev-parse", "872aede^{commit}"], cwd=ROOT, text=True
    ).strip()
    output = OUT / "release_replay"
    output.mkdir(exist_ok=True)
    if shutil.disk_usage(output).free < 1_000_000_000:
        raise OSError("Insufficient free space for isolated release tests")
    archive = {"revision": revision, "files": {}, "release_tests": {}}
    expected = json.loads((ROOT / "results/v8/manifests/checksums.json").read_text())
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp)
        for directory in [
            "v6",
            "v7",
            "v8",
            "v5/cache",
            "v5/tables",
            "v4/reassessment/cache",
            "v4/reassessment/tables",
        ]:
            shutil.copytree(ROOT / "results" / directory, stage / "results" / directory)
        (stage / "notebooks").mkdir()
        for version in (7, 8):
            for ext in ["ipynb", "html"]:
                name = f"QACS_IDS_Cross_Domain_V{version}." + ext
                blob = subprocess.check_output(
                    ["git", "show", revision + ":notebooks/" + name], cwd=ROOT
                )
                content = blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                dest = output / name
                if not dest.exists():
                    dest.write_bytes(content)
                if dest.read_bytes() != content:
                    raise ValueError("Previous notebook export differs")
                if version == 8 and digest(dest) != expected["notebooks\\" + name]:
                    raise ValueError("V8 checksum mismatch")
                shutil.copyfile(dest, stage / "notebooks" / name)
                archive["files"][name] = dict(
                    repository_sha256=hashlib.sha256(blob).hexdigest(),
                    windows_sha256=digest(dest),
                    checked_against_manifest=version == 8,
                )
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", f"results/v{version}/tests"],
                cwd=stage,
                capture_output=True,
                text=True,
                errors="replace",
            )
            (output / f"v{version}.log").write_text(
                proc.stdout + proc.stderr, encoding="utf8"
            )
            archive["release_tests"][str(version)] = dict(
                exit_code=proc.returncode, summary=proc.stdout.splitlines()[-1:]
            )
    save("release_replay/verification.json", archive)


if __name__ == "__main__":
    run()
