"""Verify sealed explanation tables and summarize exploratory paired contrasts."""
from pathlib import Path
import sys
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.replay import load_bundle, sealed_runs, canonical_digest

METRICS = ['stability_cosine', 'stability_overlap', 'fidelity_gap']
KEY = ['experiment', 'seed', 'condition']
CONDITIONS = {'clean_source', 'cross_benchmark', 'small_noise'}


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        np.asarray(p)[order] * np.arange(len(p), 0, -1)))
    return adjusted


def validate_pairs(pairs, scores, parents):
    lineage = ['model_hash','feature_mapping_hash','run_id','data_mode',
               'target_cohort_sha256','source_cohort_sha256']
    expected = {(e,s,c) for e,s in parents for c in CONDITIONS}
    if set(map(tuple,scores[KEY].values)) != expected or len(scores) != len(expected):
        raise ValueError('Incomplete or duplicate conditions')
    if pairs.pair_id.isna().any() or pairs.pair_id.duplicated().any():
        raise ValueError('Invalid pair IDs')
    if not np.isfinite(scores[METRICS].values).all() or not scores.condition_status.eq('complete').all():
        raise ValueError('Incomplete measurements')
    rows = []
    for key, g in pairs.groupby(KEY,dropna=False):
        if key not in expected:
            raise ValueError('Unknown condition')
        row = scores.set_index(KEY).loc[key]
        for field in lineage + ['shap_config_hash']:
            value = row[field]
            if pd.isna(value) or not g[field].eq(value).all() or value != parents[key[:2]].get(field,value):
                raise ValueError('Lineage mismatch ' + field)
        n = g.original_sample_id.nunique()
        if n != 2000 or len(g) != n or row.n_matched_pairs != n or row.invalid_pair_count != 0:
            raise ValueError('Incorrect pair count')
        if key[2] == 'clean_source' and not g.original_sample_id.eq(g.modified_sample_id).all():
            raise ValueError('Invalid identity control')
        rows.append(dict(zip(KEY,key),distinct_original_ids=n))
    if len(rows) != len(expected):
        raise ValueError('Missing pairs')
    return scores.merge(pd.DataFrame(rows),on=KEY,validate='one_to_one')


def main():
    runs = sealed_runs(ROOT)
    parents = {}
    release = ROOT/'results/runs/explanations/releases/008e9af6-b9b5-4745-a274-8057f7c71147'
    seal = json.loads((release/'release.json').read_text())
    for e in ('E1','E3'):
        for s in (11,22,42):
            m = runs[e,s]
            if seal['parents'][m['run_id']] != canonical_digest(m):
                raise ValueError('Wrong parent')
            bundle, _ = load_bundle(m, ROOT)
            parents[e,s] = bundle['lineage']
    def table(name, key):
        f = release/(name+'.csv')
        if hashlib.sha256(f.read_bytes()).hexdigest() != seal['output_hashes'][key]:
            raise ValueError('Unsealed table')
        return pd.read_csv(f)
    raw = table('shap_reliability','shap_reliability')
    absent = raw[raw.condition.eq('valid_adversarial')]
    if (len(absent)!=6 or set(zip(absent.experiment,absent.seed))!=set(parents)
            or not absent.condition_status.eq('not_run').all()
            or not absent.n_matched_pairs.eq(0).all() or absent[METRICS].notna().any().any()):
        raise ValueError('Unexpected adversarial results')
    scores = validate_pairs(table('shap_pair_manifest','shap_pairs'),
                            raw.drop(absent.index),parents)
    missing = table('shap_missing_conditions','shap_missing')
    if (len(missing)!=6 or set(zip(missing.experiment,missing.seed))!=set(parents)
            or not missing.missing_condition.eq('valid_adversarial').all()
            or not missing.matched_pairs.eq(0).all()):
        raise ValueError('Review missing conditions')
    tests = []
    for metric in METRICS:
        values = scores.pivot(index=['experiment','seed'],columns='condition',values=metric)
        delta = values.cross_benchmark - values.clean_source
        p = wilcoxon(delta, alternative='two-sided',method='exact').pvalue
        tests.append(dict(metric=metric,paired_runs=len(delta),mean_difference=delta.mean(),p=p))
    results = pd.DataFrame(tests)
    results['p_holm'] = holm(results.p)
    print(results.to_string(index=False))
    pd.concat([scores,absent.assign(distinct_original_ids=0)]).to_csv(
        OUT/'verified_conditions.csv',index=False)
    results.to_csv(OUT/'cross_benchmark_exploratory.csv',index=False)


if __name__ == '__main__':
    main()
