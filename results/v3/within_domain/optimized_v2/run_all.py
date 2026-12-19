"""Rebuild isolated same-domain evidence from the repository's original cohorts."""
import subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
for stage in ['prepare','train','screen','evaluate','explain','stats','report']:
    subprocess.run([sys.executable,'-B',str(here/'scripts'/f'{stage}.py')],check=True,cwd=here)
