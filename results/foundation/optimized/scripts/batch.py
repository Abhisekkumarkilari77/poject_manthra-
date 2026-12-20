from shared import *
import subprocess


if len(sys.argv) < 2:
    raise SystemExit("Usage: batch.py <script> [<script> ...]")

for script in sys.argv[1:]:
    path = B / 'scripts' / f'{script}.py'
    if not path.is_file():
        raise FileNotFoundError(path)
    jobs = [
        subprocess.Popen(
            [sys.executable, '-B', str(path), str(seed)],
            cwd=ROOT,
        )
        for seed in (11, 22, 42)
    ]
    return_codes = [job.wait() for job in jobs]
    if any(return_codes):
        raise RuntimeError(f"{script} failed: return codes {return_codes}")

