PYTHON ?= python3

.PHONY: install-dev test lint build clean

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m ruff check .

build:
	$(PYTHON) -m build

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f -name "*.py[co]" -delete
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov *.egg-info
