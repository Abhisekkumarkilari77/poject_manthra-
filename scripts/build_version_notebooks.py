"""Generate individual pre-rendered .ipynb notebooks for every results version."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks" / "versions"

VERSIONS = [
    ("v2", "V2_Outputs.ipynb", "V2 — Early Selective & Robustness Experiments"),
    ("v3", "V3_Outputs.ipynb", "V3 — Six-Direction (E1–E6) Scientific Validation"),
    ("v4", "V4_Outputs.ipynb", "V4 — Methodological Reassessment & Boundaries"),
    ("v5", "V5_Outputs.ipynb", "V5 — CIC Alignment & Feature Contract Verification"),
    ("v6", "V6_Outputs.ipynb", "V6 — Three-Benchmark Validation & Audits"),
    ("v7", "V7_Outputs.ipynb", "V7 — Cross-Domain Improvement Experiments"),
    ("v8", "V8_Outputs.ipynb", "V8 — Multi-Classifier & Diagnostic Experiments"),
    ("v9", "V9_Outputs.ipynb", "V9 — Frozen Baseline & Statistical Validation"),
    ("v10", "V10_Outputs.ipynb", "V10 — Config-Driven Scientific Gate Evaluation"),
    ("foundation", "Foundation_Outputs.ipynb", "Foundation — Archive & Schema Forensic Audit"),
    ("replacement_classifier", "ReplacementClassifier_Outputs.ipynb", "Replacement Classifier — E1–E6 Gate Evaluation"),
    ("unified", "Unified_Outputs.ipynb", "Unified — Path-Dependent SHAP, V_soft & Selective Policies"),
    ("root_cause_fix", "RootCauseFix_Outputs.ipynb", "Root-Cause Fix — 500-Pair Gap 5, LODO & F_COMMON_V2"),
    ("final_resolution", "FinalResolution_Outputs.ipynb", "Final Resolution — Consolidated 8-Gap Outputs"),
]


def _md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in text.splitlines()]}


def _csv_cell(csv_path: Path) -> dict:
    rel = str(csv_path.relative_to(ROOT)).replace("\\", "/")
    code = f"import pandas as pd\ndf = pd.read_csv('../../{rel}')\ndf.head(25)"
    outputs = []
    try:
        df = pd.read_csv(csv_path, nrows=25)
        html = df.to_html(border=0, classes="dataframe", index=False)
        outputs.append(
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {
                    "text/markdown": [f"**`{rel}`** (showing top {len(df)} rows)"],
                    "text/plain": [rel],
                },
            }
        )
        outputs.append(
            {
                "output_type": "display_data",
                "metadata": {},
                "data": {"text/html": [html], "text/plain": [df.to_string(index=False)]},
            }
        )
    except Exception as exc:
        outputs.append({"output_type": "stream", "name": "stderr", "text": [f"Could not read {rel}: {exc}\n"]})
    return {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": outputs,
        "source": [ln + "\n" for ln in code.splitlines()],
    }


def _img_cell(png_path: Path) -> dict:
    rel = str(png_path.relative_to(ROOT)).replace("\\", "/")
    code = f"from IPython.display import Image, display\ndisplay(Image(filename='../../{rel}'))"
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    outputs = [
        {
            "output_type": "display_data",
            "metadata": {},
            "data": {"image/png": b64, "text/plain": [f"<Image: {rel}>"]},
        }
    ]
    return {
        "cell_type": "code",
        "execution_count": 1,
        "metadata": {},
        "outputs": outputs,
        "source": [ln + "\n" for ln in code.splitlines()],
    }


def build_one(folder: str, nb_name: str, title: str) -> tuple[str, int]:
    vdir = ROOT / "results" / folder
    cells = [_md_cell(f"# {title}\n\nSource directory: `results/{folder}/`")]

    mds = sorted(vdir.rglob("*.md"))[:5]
    if mds:
        links = "\n".join(f"- `{p.relative_to(ROOT).as_posix()}`" for p in mds)
        cells.append(_md_cell(f"## Key Reports\n{links}"))

    csvs = sorted(
        [p for p in vdir.rglob("*.csv") if p.stat().st_size < 5 * 1024 * 1024],
        key=lambda p: (len(p.parts), p.name),
    )[:15]
    if csvs:
        cells.append(_md_cell(f"## Tables ({len(csvs)} shown)"))
        for c in csvs:
            cells.append(_csv_cell(c))

    pngs = sorted(vdir.rglob("*.png"))[:10]
    if pngs:
        cells.append(_md_cell(f"## Figures ({len(pngs)} shown)"))
        for img in pngs:
            cells.append(_img_cell(img))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_file = OUT_DIR / nb_name
    out_file.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return out_file.name, len(cells)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for folder, nb_name, title in VERSIONS:
        if (ROOT / "results" / folder).exists():
            name, n_cells = build_one(folder, nb_name, title)
            print(f"Created notebooks/versions/{name} ({n_cells} cells)")


if __name__ == "__main__":
    main()
