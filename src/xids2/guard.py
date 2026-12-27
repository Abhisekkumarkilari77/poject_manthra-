"""Check the files named in every committed lock.json against their recorded hashes."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def locked_files(lock: dict) -> dict:
    """Flat locks map path to hash; study locks keep that mapping under 'outputs'. Label entries are not read."""
    table = lock.get("outputs", lock)
    return {k: v for k, v in table.items() if isinstance(v, str) and len(v) == 64 and ("/" in k or "\\" in k)}


def snapshot() -> dict:
    """State of every lock and of every file it names."""
    cache, out = {}, {}
    for name in subprocess.check_output(["git", "ls-files", "*lock.json"], cwd=ROOT, text=True).split():
        lock = json.loads((ROOT / name).read_text(encoding="utf-8"))
        files = {}
        for key, want in locked_files(lock).items():
            path = Path(key) if Path(key).is_absolute() else ROOT / key
            if path not in cache:
                cache[path] = sha256(path) if path.exists() else None
            files[key] = "missing" if cache[path] is None else "ok" if cache[path] == want else "changed"
        out[name] = {"lock_sha256": sha256(ROOT / name), "files": files}
    return out
