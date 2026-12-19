from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summary import *
import nbformat
def test_release():
 assert snap()==json.loads(Path('results/v7/manifests/v6.json').read_text())
 for f,h in json.loads((O/'manifests/checksums.json').read_text()).items():assert sha(f)==h,f
 book=nbformat.read('notebooks/QACS_IDS_Cross_Domain_V8.ipynb',4)
 nbformat.validate(book)
 outputs=[o for c in book.cells for o in c.get('outputs',[])]
 assert not any(o.output_type=='error' for o in outputs)
 assert sum('image/png' in o.data for o in outputs)==13
 assert len(list((O/'reports').glob('*.md')))==11
 for name,keys,count in [('grid',['features','model'],540),('policies',['requested','policy','mode'],3240),('quality',['condition'],216),('risks',['method'],504),('adapt',['method'],108)]:
  t=read(name)
  assert len(t)==count and not t.duplicated(['experiment','seed']+keys).any()
  assert t.groupby(keys).size().eq(18).all()
 p=read('policies')
 assert np.allclose(p.coverage+p.workload,1)
 totals=p.assign(correct=p.tp+p.tn+p.correct_referred,errors=p.fp+p.fn+p.errors_referred)
 assert totals.groupby(['experiment','seed'])[['correct','errors']].nunique().eq(1).all().all()
 a=read('grid').query("features==3 and model=='ET'").sort_values(['experiment','seed'])
 b=read('quality').query('condition==0').sort_values(['experiment','seed'])
 assert np.array_equal(a[['tn','fp','fn','tp']].values,b[['tn','fp','fn','tp']].values)
 assert read('quality').failures.sum()==0
 assert read('additivity').max_error.max()<1e-4
 print('PASS: hashes, notebook, grid, frozen predictions, coverage, measurement checks, SHAP and V6 snapshot')
if __name__=='__main__':test_release()
