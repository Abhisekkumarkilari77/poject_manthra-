.PHONY: env verify map baselines cross risk attacks xai stats synthetic test check

env:
	pip install -r requirements.txt

verify:
	python -m src.data.validation_cli --all

map:
	python -m src.data.feature_mapping_cli --check

baselines:
	python scripts/run_all.py --stage baselines --seeds 5

cross:
	python scripts/run_all.py --stage cross_benchmark --seeds 5

risk:
	python scripts/run_all.py --stage risk_engine --seeds 5

attacks:
	python scripts/run_all.py --stage attacks --seeds 5

xai:
	python scripts/run_all.py --stage xai --seeds 3

stats:
	python scripts/make_tables.py

synthetic:
	python scripts/run_all.py --stage all --synthetic --seeds 3
	python scripts/make_tables.py --synthetic

test:
	pytest -q

check:
	python scripts/check_outputs.py
