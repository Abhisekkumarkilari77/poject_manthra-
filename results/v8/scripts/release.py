from publish import *
def release():
 plots()
 (O/'reports').mkdir(exist_ok=True)
 shell=InteractiveShell.instance()
 book=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
 cells=book.cells
 def code(src):
  with capture_output() as captured:result=shell.run_cell(src)
  result.raise_error()
  outputs=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in captured.outputs]
  cells.append(nb.v4.new_code_cell(src,outputs=outputs,execution_count=sum(c.cell_type=='code' for c in cells)+1))
 cells.append(nb.v4.new_markdown_cell('# Cross-domain detection · V8\n\n**Six directions · Three seeds · Four open claims**\n\nFalse alarms fell alongside attack recall. The primary model missed three out of four attacks on average. The figures below use archived V8 outputs. REBUILD runs the local scripts. Narrative findings describe the original run.'))
 code("""from pathlib import Path
import pandas as pd, sys, subprocess
from IPython.display import display, Image
root=next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'results/v8/scripts').exists())
folder=root/'results/v8'
REBUILD=False
if REBUILD:
    for args in [['batch.py','train','diagnose','selection','risk','qualitycheck','explain','ers'],['summary.py'],['release.py']]:
        subprocess.run([sys.executable,'-B',str(folder/'scripts'/args[0]),*args[1:]],cwd=root,check=True)
display(pd.read_csv(folder/'baseline/matched.csv').groupby('version')[['balanced','recall','fpr']].mean())""")
 for name,title,key,expr,figs,body in sections:
  t=read(key);table=eval(expr).round(5)
  report='# '+title+'\n\n'+body
  (O/f'reports/V8_{name}.md').write_text(report+'\n\n    '+table.to_string().replace('\n','\n    ')+'\n\n'+''.join(f'![Figure {n}](../figures/{n:02}.png)\n' for n in figs),encoding='utf8')
  cells.append(nb.v4.new_markdown_cell('#'+report))
  code(f"t=pd.read_csv(folder/'{paths.get(key,key)}.csv')\ndisplay(({expr}).round(5))\nfor n in {figs}:\n    display(Image(filename=str(folder/f'figures/{'{n:02}'}.png'),width=900))")
 nb.validate(book)
 assert sum('image/png' in o.data for c in cells for o in c.get('outputs',[]))==13
 p=R/'notebooks/QACS_IDS_Cross_Domain_V8.ipynb'
 nb.write(book,p);html=HTMLExporter(exclude_input=True).from_notebook_node(book)[0]
 assert html.count('data:image/png;base64,')>=13
 p.with_suffix('.html').write_text(html,encoding='utf8')
 (O/'manifests').mkdir(exist_ok=True)
 (O/'manifests/checksums.json').write_text(json.dumps({str(f.relative_to(R)):sha(f) for f in [p,p.with_suffix('.html'),*O.rglob('*.csv'),*O.rglob('*.py'),*O.rglob('*.joblib'),*O.rglob('*.png'),*O.rglob('*.md')]} ,indent=2))
 print('Published',p)
if __name__=='__main__':release()
