"""Where this study may write, its settings, and how it borrows code from the rest of the project."""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
sys.dont_write_bytecode = True  # importing project code must not write into it
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))


def out(*parts):
    """A path inside this folder, with its parent folders made."""
    path = HERE.joinpath(*parts).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError(f"outside {HERE.name}: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load(name, relative):
    """A project file as a module. By file path, because several studies have modules of the same name."""
    key = f"lab_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]
