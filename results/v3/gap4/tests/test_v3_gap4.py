import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clean_audit import counts


class CleanAuditTests(unittest.TestCase):
    def test_partition_excludes_benign(self):
        self.assertEqual(counts([1,1,1,1,0],[1,1,0,0,1],[1,0,0,1,1]),
                         dict(attacks=4,A=1,B=1,C=2,missed_inspected=1))

    def test_no_detections(self):
        self.assertEqual(counts([1],[0],[1])['A'],0)

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            counts([1,0],[1],[1,0])

    def test_missing_decision(self):
        with self.assertRaises(ValueError):
            counts([1],[1],[float('nan')])

    def test_clean_lineage_is_complete(self):
        import csv
        import hashlib
        import json
        base = Path(__file__).resolve().parents[1]
        path = base/'phase1/clean_cohort_counts.csv'
        audit = json.loads((base/'manifests/protected_files_verification.json').read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), audit['clean_counts_sha256'])
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r['experiment'],int(r['seed'])) for r in rows},
                         {(e,s) for e in ('E1','E3') for s in (11,22,42)})
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in 'ABC'),int(r['attacks']))
            self.assertLessEqual(int(r['missed_inspected']),int(r['C']))
