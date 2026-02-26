.PHONY: install format test test-cov test-unit test-integration test-fast unittest

install:
	@if [ -z "$$CONDA_PREFIX" ]; then \
		echo "Error: activate a conda environment before running 'make install'." >&2; \
		exit 1; \
	fi
	python -m pip install --upgrade pip
	python -m pip install -e .[dev]

format:
	python -m isort posterior_rl tests
	python -m black posterior_rl tests
	python -m flake8 posterior_rl tests

test:
	python -m pytest

test-cov:
	python -m pytest --cov=posterior_rl --cov-report=term-missing --cov-report=xml

test-unit:
	python -m pytest -m unit

test-integration:
	python -m pytest -m integration

test-fast:
	python -m pytest -m "unit and not slow"

unittest: test
