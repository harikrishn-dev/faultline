# Third-Party Notices & Attributions

## Benchmark Dataset: RCAEval

FaultLine evaluates root-cause analysis algorithms on **RCAEval**, a multi-modal microservice root-cause analysis benchmark.

- **Repository**: https://github.com/phamquiluan/RCAEval (MIT License)
- **Parquet Mirror**: https://huggingface.co/datasets/phamquiluan/RCAEval (MIT License)
- **Original Archive**: https://zenodo.org/records/14590730 (Creative Commons Attribution 4.0 / MIT per repository)
- **Citation**:
  > Luan Pham, Huong Ha, Hongyu Zhang. *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems.* arXiv:2412.17015 (2024) / WWW 2025.

No RCAEval dataset files are committed to this repository. Use `scripts/download_data.py` to fetch data locally.

## Python Open-Source Dependencies

- **pandas** (BSD-3-Clause) — tabular telemetry handling
- **PyArrow** (Apache-2.0) — columnar Parquet I/O with column projection
- **DuckDB** (MIT) — fast local analytical queries over Parquet telemetry
- **NumPy** (BSD-3-Clause) — numerical arrays and vectorised scoring
- **SciPy** (BSD-3-Clause) — statistical distributions and bootstrap intervals
- **scikit-learn** (BSD-3-Clause) — logistic regression and gradient boosting rankers
- **NetworkX** (BSD-3-Clause) — directed service call graph and personalised PageRank
- **FastAPI** (MIT) & **Uvicorn** (BSD-3-Clause) — REST API and live chaos lab services
- **Pydantic** (MIT) — strict typed schemas and request validation
- **pytest** (MIT), **Hypothesis** (MPL-2.0), **Ruff** (MIT), **mypy** (MIT) — testing and static analysis

## Frontend Open-Source Dependencies

- **React** (MIT), **TypeScript** (Apache-2.0), **Vite** (MIT)
- **Apache ECharts** (Apache-2.0) — interactive time-series, onset-band, and trust-curve charts
- **Cytoscape.js** (MIT) — interactive microservice dependency graph
