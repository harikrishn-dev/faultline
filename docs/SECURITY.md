# FaultLine — Security & Dependency Audit

## 1. Local-First Security Controls

- **Loopback binding by default**: `uvicorn` and `lab/run_lab.py` bind to `127.0.0.1` (never `0.0.0.0`).
- **Allow-listed opaque case IDs**: All `/api/cases/{id}/*` routes validate `id` against `^[a-z0-9_]{3,64}$` and resolve strictly against the in-memory `CaseRegistry` allow-list. No client-supplied filesystem paths are accepted.
- **Local-only fault injection**: `POST /api/lab/faults` and `DELETE /api/lab/faults` enforce loopback client checks (`127.0.0.1`, `::1`, `localhost`) and bound fault duration (`5..120 s`) and intensity (`0.1..10.0`), with automatic expiry and a stop-all kill switch.
- **CORS restriction**: Restricted to local Vite dev/preview origins (`127.0.0.1:5173`, `localhost:5173`, `127.0.0.1:4173`, `localhost:4173`).
- **No unsafe deserialisation or dynamic execution**: Zero `eval()`, `exec()`, or untrusted `pickle.load()` in product code. All telemetry uses Parquet/JSON/CSV and Pydantic validation.
- **Zero secrets**: No API keys, tokens, or credentials exist in code, tests, or git history.

## 2. Automated Dependency Audit Results

Measured on **2026-12-23** on the Linux sandbox build environment:

### Python (`python3 -m pip_audit`)
- Scanned the full VM Python environment; **23 pre-installed system/environment packages** reported advisories (e.g., system `cryptography 38.0.4`, `dnspython 2.3.0`, `geopandas 1.0.1`, `h11 0.14.0`, `h2 4.1.0`).
- None of FaultLine's core scientific dependencies (`pandas 2.2.3`, `pyarrow 26.0.1`, `duckdb 2.0.1`, `numpy 2.1.3`, `scipy 1.15.2`, `scikit-learn 1.9.1`, `networkx 3.6.1`, `fastapi 0.139.2`, `pydantic 2.13.5`) had unpatched advisories flagged.
- **Recommendation**: Install FaultLine inside an isolated `.venv` (`.\tasks.ps1 setup`) so legacy OS-level Python packages are excluded.

### Node / Frontend (`cd web && npm audit`)
- Total vulnerabilities reported: **3** (`2 moderate`, `1 critical`, `0 high`, `0 low`) across 73 installed packages — all confined to the dev-time bundler toolchain (`vite 5.4.11` / transitive dev deps), with **0** advisories in runtime libraries (`react 18.3.1`, `echarts 5.5.1`, `cytoscape 3.30.4`).
- Static production output (`web/dist/`) ships only compiled static JS/CSS/JSON assets with no Node server exposed.
