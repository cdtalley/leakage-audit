.PHONY: install test lint demo sample

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check . && ruff format --check .

demo:
	python -m leakage_audit demo --out docs

sample:
	python examples/make_sample_report.py
