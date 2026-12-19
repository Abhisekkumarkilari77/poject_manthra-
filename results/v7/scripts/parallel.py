from core import *
import subprocess
seeds=list(map(int,sys.argv[1:])) or [11,22,42]
jobs=[subprocess.Popen([sys.executable,'-B',str(O/'scripts/explain.py'),str(s)]) for s in seeds]
assert [j.wait() for j in jobs]==[0]*len(seeds)
for name in ['explanation_reliability','grouped_feature_results','shap_correctness_audit']:
 save('gap5/'+name,pd.concat([pd.read_csv(O/f'gap5/{s}{name}.csv') for s in [11,22,42]]))

