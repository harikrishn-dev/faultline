# FaultLine — Project Status

## Completed
- **Phase 0**: Capability check, portfolio inspection (`pipepulse`, `evalguard`), name collision check (`harikrishn-dev/faultline` created PUBLIC).
- **Milestone 0**: Repo scaffold, `LICENSE`, `THIRD_PARTY_NOTICES.md`, `pyproject.toml`, `docs/ARCHITECTURE.md`, `docs/DECISIONS.md`.
- **Milestone 1**: `scripts/download_data.py` (SHA-256 checksums, `PAR1` footer check, resume, `--sample`), typed ingestion, opaque IDs, seeded cropping (>= 4 min pre-onset), leakage tests.
- **Milestone 2 & 3**: Robust CUSUM onset estimator (Lindley vectorised), all 8 rankers (including DuckDB trace call-graph PPR with documented fallback, LOSO Logistic Regression & GBDT, onset-marginalised ensemble), deterministic evidence builder (no LLM), trust lab, evaluation harness (95% cluster bootstrap + paired tests), Markdown report generator.
- **Milestone 4**: Pre-registered `docs/EVALUATION_PROTOCOL.md` committed before test runs; evaluated 609 RCAEval cases across RE1 (319), RE2 (219), RE3 (71) with peak OS RSS 1,730.56 MB; wrote `docs/RESULTS.md` and `docs/LIMITATIONS.md`; exported `web/public/demo_bundle.json` (12 real cases including 5 failures).
- **Milestone 5**: FastAPI backend (`src/faultline/api/app.py`, all 10 endpoints) + React/TypeScript/Vite/ECharts/Cytoscape.js frontend (`web/`, all 6 screens, light/dark, hidden Reveal, static replay mode).
- **Milestone 6**: 5-service toy live chaos lab (`lab/run_lab.py`, no Docker) + `tests/integration/test_live_lab.py`.
- **Milestone 7**: `scripts/benchmark_perf.py`, `Makefile`, `tasks.ps1`, CI & Pages workflows, `docs/SECURITY.md` (`pip-audit` + `npm audit`), `docs/DEMO_SCRIPT.md`, `docs/INTERVIEW.md`, `README.md`.

## Remaining / Unverified Notes
- **Playwright E2E & GIF recording**: Playwright browser binaries are not installed in the sandbox VM, so browser E2E test execution and a 30-second screen-recorded GIF could not be captured inside the headless container.
- **GitHub Actions workflows**: `.github/workflows/ci.yml` and `.github/workflows/pages.yml` require the `workflow` OAuth scope when pushed via API; see `faultline.zip` or local git push instructions if not yet present on remote.

## Verification Commands
```bash
ruff check src tests scripts lab
mypy src/faultline
pytest --cov=src/faultline --cov-report=term-missing
cd web && npm run build
```
