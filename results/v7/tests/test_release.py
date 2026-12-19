from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from verify import *
import nbformat
def test_release():
 check()
 p=R/"notebooks/QACS_IDS_Cross_Domain_V7.ipynb"
 book=nbformat.read(p,4)
 nbformat.validate(book)
 outputs=[o for c in book.cells for o in c.get("outputs",[])]
 assert all(o.output_type!="error" for o in outputs)
 assert sum("image/png" in o.data for o in outputs)==24
 assert p.with_suffix(".html").read_text(encoding="utf8").count("data:image/png;base64,")>=24
 assert len(list((O/"reports").glob("*.md")))==8
 for name,count in [("classification/metrics",414),("gap2/risk_fusion_ablation",288),("gap3/policy_comparison",1512),("gap4/measurement_noise_results",144),("gap5/explanation_reliability",864)]:
  t=read(name)
  assert len(t)==count and t.groupby(["experiment","seed"]).ngroups==18
 print("Release checks passed")
if __name__=="__main__":test_release()
