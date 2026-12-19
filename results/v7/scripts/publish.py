from reports import *
import nbformat as nb
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
shell=InteractiveShell.instance()
book=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
cells=book.cells
def code(src):
 with capture_output() as captured:
  result=shell.run_cell(src)
 result.raise_error()
 outputs=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in captured.outputs]
 cells.append(nb.v4.new_code_cell(src,outputs=outputs,execution_count=sum(c.cell_type=='code' for c in cells)+1))
cells.append(nb.v4.new_markdown_cell('# Cross-domain detection · V7\n\n**E1–E6 · Three seeds · Four open questions**\n\nRisk scores now vary, but ranking worsens. Recall gains come with excessive false alarms. Saved results are embedded below. Set REBUILD to True to rerun the scripts against the local project caches. The written interpretations describe the archived V7 run.'))
code("""from pathlib import Path
import subprocess, sys
import pandas as pd
from IPython.display import display, Image
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'results/v7/scripts').exists())
folder = root/'results/v7'
REBUILD = False
if REBUILD:
    for script in ['core','train','evaluate','parallel','summary','verify','reports','plots']:
        subprocess.run([sys.executable,'-B',str(folder/'scripts'/(script+'.py'))],cwd=root,check=True)
display(pd.read_csv(folder/'V7_COMPLETION_MATRIX.csv'))""")
for name,title,body,path,expr,start,stop in sections:
 cells.append(nb.v4.new_markdown_cell('## '+title+'\n\n'+body))
 code(f"t = pd.read_csv(folder/'{path}.csv')\ndisplay(({expr}).round(5))\nfor i in range({start}, {stop+1}):\n    display(Image(filename=str(folder/f'figures/{{i:02}}.png'), width=900))")
for _,title,body in end:cells.append(nb.v4.new_markdown_cell('## '+title+'\n\n'+body))
nb.validate(book)
assert sum('image/png' in o.data for c in cells for o in c.get('outputs',[]))==24
p=R/'notebooks/QACS_IDS_Cross_Domain_V7.ipynb'
nb.write(book,p);html=HTMLExporter(exclude_input=True).from_notebook_node(book)[0]
assert html.count('data:image/png;base64,')>=24
p.with_suffix('.html').write_text(html,encoding='utf8')
print('Executed and exported',p)

