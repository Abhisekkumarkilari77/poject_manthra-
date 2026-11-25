"""Lightweight I/O helpers for configs, JSON reports, and directories."""

from pathlib import Path
import json
import subprocess
import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if missing and return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_yaml(path: str | Path) -> dict:
    """Load a YAML configuration file safely."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: str | Path) -> Path:
    """Write an object to a JSON file, creating parent directories."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    return p


def load_json(path: str | Path):
    """Read a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def git_commit_hash() -> str:
    """Return short git commit hash if inside a git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"
