from common import *
import subprocess
for script in sys.argv[1:]:
 jobs=[subprocess.Popen([sys.executable,'-B',str(O/f'scripts/{script}.py'),str(s)]) for s in (11,22,42)]
 if any([j.wait() for j in jobs]):raise RuntimeError(script)
