# Full pipeline. Classical sweep ~25 min, neural sweep a few hours on 2 CPU cores.
PY ?= python3
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

.PHONY: data splits classical neural pretrained robustness report test all

data:
	bash scripts/fetch_data.sh

splits: data
	$(PY) scripts/make_splits.py

classical:
	$(PY) scripts/run_classical.py

neural:
	$(PY) scripts/run_neural.py

pretrained:
	$(PY) scripts/run_pretrained.py

robustness:
	$(PY) scripts/robustness.py

report:
	$(PY) scripts/analyze.py

test:
	$(PY) -m pytest -q

all: splits classical neural robustness report
