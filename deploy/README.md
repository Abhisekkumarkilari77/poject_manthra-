# Online dashboard (Vercel)

`deploy/vercel` is what Vercel serves: the same dashboard page, with the trained models saved as plain arrays so that they fit.

- Build again after a change: `python deploy/export.py`
- Compare with the original dashboard: `python deploy/check.py cic` and `python deploy/check.py unsw`

Differences from the local dashboard: training is switched off, uploads are limited to 4 MB and 40,000 flows, the example flows come from 400 saved
test flows per dataset, and the four feature-study models (`without_...`) are left out. No full dataset is uploaded.
