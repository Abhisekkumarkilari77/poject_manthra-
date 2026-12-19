"""Refresh the selected result sections by stable metadata, independent of their titles."""
from pathlib import Path
import argparse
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
G4 = """## Query-limited robustness

The fixed archive covers three evaluation methods, four query limits and three seeds per direction. Each of the 216 configurations has 200 observations. These are repeated measurements of the same target flows within a run.

The analysis uses paired Friedman tests for budget and method effects, and one-sided paired Wilcoxon tests for inspection at 250 queries. Holm correction covers all 42 tests. A block with no within-flow change receives p = 1. Unconditional misses include attacks missed before the comparison. Conditional rates are undefined when there were no initially detected and accepted flows.
"""
CODE4 = (
    """# Six-direction robustness results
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
    display(Markdown(f'### Robustness tests · {h4.significant_holm_0_05.sum()} of 42 tests below 0.05 after Holm correction'))
    h4['hypothesis_part'] = h4.hypothesis_part.replace({
        'H4a_budget_effect': 'Budget effect', 'H4b_attack_type_effect': 'Method effect',
        'H4c_qacs_vs_ungated_rf': 'Inspection benefit'})
    display(h4.style.format({'p_raw':'{:.4g}', 'p_holm':'{:.4g}', 'stat':'{:.3f}'}).hide(axis='index'))
display(Image(filename=str(g4 / 'figures/attack_vs_budget_6dir.png')))
"""
)


def render_html(nb):
    if nb.metadata.get('compact_results'):
        from copy import deepcopy
        nb = deepcopy(nb)
        first = next(i for i,c in enumerate(nb.cells) if c.metadata.get('qacs_section') == 8)
        nb.cells = [nb.cells[0]] + [c for c in nb.cells[first:] if c.metadata.get('qacs_section') != 7]
        nb.cells[0].source = nb.cells[0].source.split('Run the setup cells')[0]
    html, _ = HTMLExporter(exclude_input=True, exclude_output_prompt=True).from_notebook_node(nb)
    return html


def refresh_results(candidate=BOOK):
    """Rebuild saved-result displays without launching training or setup."""
    from verify_cross_outputs import verify
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    import os
    verify()
    nb = nbformat.read(candidate, as_version=4)
    shell = InteractiveShell.instance()
    cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        for i,cell in enumerate(nb.cells):
            if cell.cell_type != 'markdown' or cell.metadata.get('qacs_section',0) < 8:
                continue
            code = nb.cells[i+1]
            with capture_output() as out:
                result = shell.run_cell(code.source)
            result.raise_error()
            assert out.outputs
            code.outputs = [nbformat.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in out.outputs]
            code.execution_count = sum(c.cell_type=='code' for c in nb.cells[:i+2])
    finally:
        os.chdir(cwd)
    nbformat.validate(nb)
    html = render_html(nb)
    assert 'All selective prediction tests' in html and '<details>' in html
    nbformat.write(nb,BOOK)
    BOOK.with_suffix('.html').write_text(html,encoding='utf8')


def execute(section, heading=None, code=None, export=False):
    nb = nbformat.read(BOOK, as_version=4)
    matches = [
        i
        for i, cell in enumerate(nb.cells)
        if cell.metadata.get("qacs_section") == section
        or cell.source.startswith(f"## {section}. ")
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one notebook section {section}")
    idx = matches[0]
    if nb.metadata.get("compact_results"):
        heading = code = None
    if nb.cells[idx].cell_type == "markdown":
        if heading is not None:
            nb.cells[idx].source = heading
        nb.cells[idx].metadata.qacs_section = section
        idx += 1
    c = nb.cells[idx]
    assert c.cell_type == "code"
    if code is not None:
        c.source = code
    original = c.execution_count
    one = nbformat.v4.new_notebook(
        cells=[c], metadata=nb.metadata.copy(), nbformat_minor=nb.nbformat_minor
    )
    client = NotebookClient(one, timeout=600, kernel_name="python3", allow_errors=False)
    client.execute(cwd=str(ROOT))
    if (not c.outputs and section != 7) or any(o.output_type == "error" for o in c.outputs):
        raise ValueError("Section execution failed")
    c.execution_count = original or sum(
        v.cell_type == "code" for v in nb.cells[: idx + 1]
    )
    if section in (12, 13) and not nb.metadata.get("compact_results"):
        assert any("image/png" in o.get("data", {}) for o in c.outputs)
    if nb.nbformat_minor < 5:
        c.pop("id", None)
    nbformat.validate(nb)
    tmp = BOOK.with_suffix(".tmp")
    tmp.write_text(nbformat.writes(nb) + "\n", encoding="utf8")
    tmp.replace(BOOK)
    print("Executed", section, "outputs", len(c.outputs), flush=True)
    if export:
        # The report shows the results. The companion notebook retains runnable code.
        html = render_html(nb)
        tmp.write_text(html, encoding="utf8")
        tmp.replace(BOOK.with_suffix(".html"))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ['--refresh-results']:
        refresh_results()
        sys.exit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "section", type=int, nargs="+", choices=(3, 5, 7, *range(8, 16))
    )
    a = parser.parse_args()
    from extension_sections import G5, CODE5, OVERVIEW, CODE8

    templates = {8: (OVERVIEW, CODE8), 12: (G4, CODE4), 13: (G5, CODE5)}
    for section in a.section:
        execute(section, *templates.get(section, ()), export=section == 8)
