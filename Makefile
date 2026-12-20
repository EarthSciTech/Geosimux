# Convenience targets. Every target is a plain command you can also run by hand
# (docs/INSTALL.md). Run inside the conda environment or the container.
.PHONY: help install check-env lint format typecheck test test-core test-fenicsx \
        benchmarks baseline mp-examples phase1 phase1-quick docker-build docker-test clean

PY ?= python3
IMAGE ?= geosimux:0.1.0

help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1 | sort | sed 's/^/  make /'

install:            ## editable install with test, lint and plot extras
	$(PY) -m pip install --editable ".[dev]"

check-env:          ## pinned versions + FEniCSx smoke tests
	geosimux-check-env --strict

lint:
	ruff check src tests examples
	ruff format --check src tests examples

format:
	ruff format src tests examples
	ruff check --fix src tests examples

typecheck:
	mypy src

test-core:          ## everything that does not need FEniCSx
	$(PY) -m pytest -m "not fenicsx"

test-fenicsx:       ## FEniCSx smoke tests (container / conda env only)
	$(PY) -m pytest -m fenicsx -rs

test: lint typecheck test-core

benchmarks:         ## run registered benchmarks and compare with the committed baseline
	geosimux-benchmarks --out build/benchmark-results --baseline benchmarks/results/summary.json

baseline:           ## regenerate the committed baseline (review the diff before committing)
	geosimux-benchmarks --out benchmarks/results

mp-examples:        ## material-point example cases
	geosimux-mp configs/cases/mp_norton_creep.yaml --out build/mp_norton_creep
	geosimux-mp configs/cases/mp_norton_cyclic.yaml --out build/mp_norton_cyclic

phase1:             ## Phase 1 experiments (synthetic parameters; ~10 min)
	geosimux-phase1 --out reports/phase1

phase1-quick:       ## Phase 1 smoke run (~2 min)
	geosimux-phase1 --quick --out build/phase1

docker-build:
	docker build -f docker/Dockerfile -t $(IMAGE) .

docker-test: docker-build
	docker run --rm -v "$(CURDIR)":/work -w /work $(IMAGE) \
	  sh -c "python3 -m pip install --editable '.[test]' -q && geosimux-check-env --strict && python3 -m pytest"

clean:
	rm -rf build .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
