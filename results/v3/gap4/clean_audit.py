"""Read-only clean cohort audit. Run with python -B."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.replay import load_bundle, sealed_runs


def snapshot():
    files = {}
    for folder in ('src','scripts','configs','docs','models','tests','results/v3/gap3',
                   'results/runs/gap_evidence','results/manifests','results/tables/hypotheses_outcome.csv'):
        base = ROOT / folder
        for path in ([base] if base.is_file() else base.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                with path.open('rb') as stream:
                    files[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(stream,'sha256').hexdigest()
    return files


def counts(y, pred, accept):
    y, pred, accept = map(np.asarray, (y, pred, accept))
    for a in (y, pred, accept):
        if a.shape != y.shape or a.ndim != 1 or not np.isin(a,[0,1]).all():
            raise ValueError('Invalid clean decisions')
    attack = y == 1
    detected = attack & (pred == 1)
    return dict(attacks=int(attack.sum()), A=int((detected & (accept == 1)).sum()),
                B=int((detected & (accept == 0)).sum()), C=int((attack & (pred == 0)).sum()),
                missed_inspected=int((attack & (pred == 0) & (accept == 0)).sum()))


def main():
    before = snapshot()
    protected = sum(not p.startswith('results/') for p in before)
    runs = sealed_runs(ROOT)
    rows = []
    for exp, pair in [('E1',('cic','unsw')),('E3',('unsw','cic'))]:
        for seed in (11,22,42):
            m = runs[exp,seed]
            if (m['source'],m['target']) != pair or not Path(m['run_directory']).as_posix().startswith(f'results/runs/gap_evidence/{exp}_s{seed}/'):
                raise ValueError('Unexpected parent')
            bundle, test = load_bundle(m, ROOT)
            d = bundle['system'].decide(test.raw)
            row = counts(test.y,d['label'],d['accept'])
            print(exp, seed, row, flush=True)
            rows.append(dict(experiment=exp,seed=seed,**row,**bundle['lineage']))
    frame = pd.DataFrame(rows)
    if not frame.groupby('experiment').target_cohort_sha256.nunique().eq(1).all():
        raise ValueError('Cohorts differ across seeds')
    for sub in ('phase1','manifests'):
        (OUT/sub).mkdir(exist_ok=True)
    path = OUT/'phase1/clean_cohort_counts.csv'
    frame.to_csv(path,index=False)
    after = snapshot()
    audit = dict(protected_file_count=protected,total_files=len(before),all_unchanged=before==after,
                 changed=sorted(p for p in before.keys() | after.keys() if before.get(p)!=after.get(p)),
                 clean_counts_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),before_sha256=before)
    (OUT/'manifests/protected_files_verification.json').write_text(json.dumps(audit,indent=2))
    print(protected,len(before),before==after)
    if before != after or protected != 164:
        raise ValueError('Check protected inventory')


if __name__ == '__main__':
    main()
