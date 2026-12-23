.PHONY: install test lint typecheck api web lab sample eval demo

install:
	pip install -e ".[dev]"
	cd web && npm install

test:
	pytest --cov=src/faultline --cov-report=term-missing

lint:
	ruff check src tests scripts lab

typecheck:
	mypy src/faultline

sample:
	python scripts/download_data.py --suite RE2 --sample 15

eval:
	python scripts/run_eval.py --suite all --boot-iters 1000

demo:
	python scripts/export_demo.py
	cd web && npm run build

api:
	uvicorn faultline.api.app:app --host 127.0.0.1 --port 8000

web:
	cd web && npm run dev

lab:
	python lab/run_lab.py
