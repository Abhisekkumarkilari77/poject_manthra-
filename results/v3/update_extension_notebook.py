"""Execute only the requested notebook sections and preserve earlier experiment outputs."""
from pathlib import Path
import argparse
import os
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "notebooks/QACS_IDS_Colab_and_Jupyter.ipynb"
START = """from pathlib import Path
import pandas as pd
from IPython.display import display, Image, Markdown
root = Path('..') if Path.cwd().name == 'notebooks' else Path('.')
"""
G4 = """## 12. Gap 4 — Robustness across six transfer directions

The fixed archive covers three evaluation methods, four query limits and three seeds per direction. Each of the 216 configurations has 200 observations. These are repeated measurements of the same target flows within a run.

H4 uses paired Friedman tests for budget and method effects, and one-sided paired Wilcoxon tests for inspection at 250 queries. Holm correction covers all 42 tests. A block with no within-flow change receives p = 1. Unconditional misses include attacks missed before the comparison. Conditional rates are undefined when there were no initially detected and accepted flows.
"""
CODE4 = (
    """# 12.1 Six-direction robustness results
"""
    + START
    + """import json
g4 = root / 'results/v3/gap4_ext'
audit = json.loads((g4 / 'phase2/integrity_audit_6dir.json').read_text())
assert audit['passed'] and audit['total_rows'] == 43200 and audit['total_configs'] == 216
assert not (audit['duplicate_keys'] or audit['budget_violations'] or any(audit['identity_violations'].values()))
metrics = pd.read_csv(g4 / 'phase4/transition_and_capture_metrics_6dir.csv')
h4 = pd.read_csv(g4 / 'phase5/h4_6dir_statistical_results.csv')
assert len(metrics) == 72 and len(h4) == 42 and h4.p_holm.between(0, 1).all()
display(Markdown('**216 configurations passed validation.** All 43,200 scored inputs matched their recorded hashes.'))
display(Markdown('### Transition and inspection rates averaged over seeds'))
with pd.option_context('display.max_rows', 100, 'display.max_columns', None):
    display(metrics.round(5))
    display(Markdown(f'### H4 results · {h4.significant_holm_0_05.sum()} of 42 tests below 0.05 after Holm correction'))
    display(h4.style.format({'p_raw':'{:.4g}', 'p_holm':'{:.4g}', 'stat':'{:.3f}'}).hide(axis='index'))
display(Image(filename=str(g4 / 'figures/attack_vs_budget_6dir.png')))
"""
)


def execute(section, heading, code, export=False):
    nb = nbformat.read(BOOK, as_version=4)
    idx = next(
        i for i, c in enumerate(nb.cells) if c.source.startswith(f"## {section}. ")
    )
    assert nb.cells[idx + 1].cell_type == "code"
    nb.cells[idx].source = heading
    c = nb.cells[idx + 1]
    c.source = code
    original = c.execution_count
    one = nbformat.v4.new_notebook(
        cells=[c], metadata=nb.metadata.copy(), nbformat_minor=nb.nbformat_minor
    )
    client = NotebookClient(one, timeout=180, kernel_name="python3", allow_errors=False)
    client.execute(cwd=str(ROOT))
    if not c.outputs or any(o.output_type == "error" for o in c.outputs):
        raise ValueError("Section execution failed")
    c.execution_count = original or sum(
        v.cell_type == "code" for v in nb.cells[: idx + 2]
    )
    if section in (12, 13):
        assert any("image/png" in o.get("data", {}) for o in c.outputs)
    if nb.nbformat_minor < 5:
        c.pop("id", None)
    nbformat.validate(nb)
    tmp = BOOK.with_suffix(".tmp")
    tmp.write_text(nbformat.writes(nb) + "\n", encoding="utf8")
    tmp.replace(BOOK)
    print("Executed", section, "outputs", len(c.outputs), flush=True)
    if export:
        html, _ = HTMLExporter().from_notebook_node(nb)
        tmp.write_text(html, encoding="utf8")
        tmp.replace(BOOK.with_suffix(".html"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("section", type=int, choices=(8, 12, 13))
    a = parser.parse_args()
    if a.section == 12:
        execute(12, G4, CODE4)
    else:
        from extension_sections import G5, CODE5, OVERVIEW, CODE8

        if a.section == 13:
            execute(13, G5, CODE5)
        else:
            execute(8, OVERVIEW, CODE8, True)
