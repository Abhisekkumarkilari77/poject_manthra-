# Checks (25 December 2026)

- `tests/xids` in five parallel parts with Python 3.11: 100 passed, 0 failed (the plan's 83 is the count before 17 tests were added).
- `tests/external_nidd`: 8 passed.
- Locked files: 267 checked, 0 changed.
- G5: 120 AUROC values recomputed from saved scores. 110 match exactly; 10 differ by at most 0.00015 because scores were saved as float32.
- G6: 12 time savings recomputed from raw timings, all match. Timings were not measured again.
- G11: 168 macro-F1 values recomputed from saved decisions, all match.
- Dashboard: no dashboard file changed; the 11 pages were not reopened.

After the flow join was added: `tests/external_nidd` 12 passed; locked files rechecked.
