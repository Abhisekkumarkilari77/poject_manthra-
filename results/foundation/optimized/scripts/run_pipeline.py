import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
FOUNDATION = ROOT / 'results' / 'foundation'
SCRIPTS = FOUNDATION / 'scripts'
OPTIMIZED_SCRIPTS = FOUNDATION / 'optimized' / 'scripts'


def run(script: Path, *args: str) -> None:
    command = [sys.executable, '-B', str(script), *args]
    print('+', ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run the reproducible foundation protocol and optimized evidence pipeline.'
    )
    parser.add_argument(
        '--through',
        choices=['protocol', 'compare', 'evidence', 'optimized', 'summary', 'all'],
        default='all',
    )
    args = parser.parse_args()

    stages = [
        ('08_protocol', SCRIPTS / '08_protocol.py'),
        ('09_compare', SCRIPTS / '09_compare.py'),
        ('10_evidence', SCRIPTS / '10_evidence.py'),
    ]
    stage_indexes = {
        'protocol': 0,
        'compare': 1,
        'evidence': 2,
        'optimized': 2,
        'summary': 2,
        'all': 2,
    }

    for name, script in stages[:stage_indexes[args.through] + 1]:
        if name in {'08_protocol', '09_compare'}:
            run(script)

    if args.through in {'optimized', 'summary', 'all'}:
        run(OPTIMIZED_SCRIPTS / 'native.py')
        run(OPTIMIZED_SCRIPTS / 'batch.py', 'fit', 'evaluate', 'explain')
        run(OPTIMIZED_SCRIPTS / 'summary.py')

    if args.through in {'evidence', 'all'}:
        run(SCRIPTS / '10_evidence.py')


if __name__ == '__main__':
    main()
