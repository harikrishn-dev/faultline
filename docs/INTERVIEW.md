# FaultLine — 20 Technical Interview Questions & Answers

Every answer below references actual files and verified measurements in this repository.

1. **What problem does FaultLine solve, and how does it differ from your other repos (`pipepulse`, `evalguard`)?**
   FaultLine performs microservice incident root-cause analysis from metrics, logs, and traces *without* knowing the true fault injection time. Unlike `pipepulse` (medallion ETL contracts/PSI drift) and `evalguard` (LLM/RAG guardrails), FaultLine focuses strictly on observability telemetry, change-point onset estimation, call-graph PageRank, leave-one-system-out ML rankers, and alarm-offset stress testing, with zero LLM calls.

2. **How do you prevent label and midpoint leakage on RCAEval?**
   `src/faultline/ingest/loader.py` replaces raw case folder names (which contain the culprit service and fault) with deterministic SHA-256 opaque IDs (`fl_<suite>_<hash>`), randomly crops every window with a fixed seed (`crop_seed=42`, keeping >= 240 s before true onset so the fault is no longer at the 50% midpoint), and strips `inject_time`, `root_cause_service`, and `fault` from `IncidentCase`. `tests/leakage/test_no_leakage.py` enforces this via dataclass field inspection and AST import checks proving `onset/`, `rankers/`, `graph/`, `evidence/`, and `trust/` never import `evaluation` or `GroundTruthRecord`.

3. **How does the onset estimator work without knowing `inject_time`?**
   `src/faultline/onset/cusum.py` treats the first 120 s of the cropped window as a reference segment, computes per-series median and MAD (with IQR/std fallback), and runs exact vectorised two-sided CUSUM via Lindley's recursion ($S_t = C_t - \min_{j \le t} C_j$). Series crossing `cusum_h = 15.0` backtrack to their rise start and cast weighted votes into 10-second bins, normalised into an `OnsetDistribution` with MAP onset and an 80% uncertainty band.

4. **Why did you vectorise CUSUM with Lindley's recursion?**
   A Python `for`-loop over ~1,000 timesteps x 220 Train Ticket metrics took ~626 ms/case. Rewriting the exact recursion $S_t = \max(0, S_{t-1} + x_t)$ as `c - np.minimum(0.0, np.minimum.accumulate(c))` cut onset estimation to ~36.6 ms/case with mathematically identical output.

5. **What was your most striking empirical finding across the 609 evaluated RCAEval cases?**
   Late-alarm collapse of `n_sigma`. On RE2 (`results/eval_summary.json`, n=219), `n_sigma` scores `0.858` AC@1 at exact oracle onset (`0 s`), but plunges to `0.575` at `+30 s`, `0.160` at `+60 s`, and `0.096` at `+120 s` because post-fault spikes corrupt the pre-onset mean and standard deviation. Robust median/IQR (`baro_iqr`) and `ensemble_marginalised` retain `0.845–0.854` AC@1 at `+60 s` and `0.776–0.781` at `+120 s`.

6. **Did your onset-marginalised ensemble beat every baseline? Report any negative results.**
   No. On RE2 estimated onset, `ensemble_marginalised` scored `0.804` AC@1 (`0.954` AC@3, `0.920` Avg@5), trailing LOSO `learned_logreg` (`0.858`, paired p=0.012 vs `baro_iqr`) and `learned_gbdt` (`0.849`, p=0.014). On RE3 code-level faults (n=71), `ensemble_marginalised` (`0.704` AC@1) lost to both `learned_gbdt` (`0.845`, p=0.020) and the simple `alert_count` heuristic (`0.803` est / `0.944` oracle) because code faults trigger strong error-log bursts under-weighted by the fixed ensemble weights. Furthermore, marginalising over top-5 CUSUM bins tied point-MAP evaluation (`0.804` vs `0.804` on RE2; `0.704` vs `0.704` on RE3). All negative results are documented in `docs/RESULTS.md` and `docs/LIMITATIONS.md`.

7. **How does `GraphPPRRanker` handle systems without traces (RE1 and Sock Shop)?**
   In `src/faultline/graph/ppr.py`, when `case.traces` is absent or produces zero inter-service edges, `GraphPPRRanker` explicitly sets `metadata["fallback_used"] = "baro_iqr_no_traces"` and returns `BaroIQRRanker` scores. When traces exist, it builds a directed `caller -> callee` graph using a DuckDB parent-span join, weights edges by post-onset latency ratio and error rate, and runs personalised PageRank biased from symptomatic callers toward callees.

8. **Why use DuckDB for trace graph construction?**
   Train Ticket `traces.parquet` files contain up to 1.14M spans (~26 MB). Joining `parentSpanID -> spanID` in DuckDB (`src/faultline/graph/ppr.py`) runs in ~813 ms including Parquet scan and is cached per `IncidentCase` trace DataFrame, avoiding repeated pandas index lookups across offset sweeps.

9. **How do you prevent learned rankers from memorising service names or topologies?**
   `extract_service_features` (`src/faultline/rankers/learned.py`) computes 16 purely numerical, service-name-invariant and service-order-invariant features per service (relative BARO-IQR, N-Sigma, alert count, graph PPR, CPU/mem/latency/error/disk/socket deltas, log error rate ratio, trace error rate, modality flags). Models are trained strictly **Leave-One-System-Out (LOSO)** across `{ob, ss, tt}` in `scripts/run_eval.py`.

10. **Why use cluster bootstrap instead of a standard i.i.d. bootstrap for confidence intervals?**
    RCAEval runs 3–5 repetitions of the same `(system, service, fault)` scenario. Standard i.i.d. bootstrapping treats repetitions as independent and understates uncertainty. `src/faultline/evaluation/harness.py` resamples whole `(system, mapped_root_cause_service, fault)` clusters (`B = 1000`, seed `42`) for both CIs and paired comparisons against `baro_iqr`.

11. **How is `-db` service mapping handled without leaking labels?**
    `map_db_service` (`carts-db -> carts`, etc.) is applied **only** inside `src/faultline/evaluation/harness.py` during scoring (`score_ranking`), deduplicating mapped services while preserving their highest rank. Raw container names remain untouched during inference and UI display.

12. **How do you guarantee deterministic evidence without an LLM?**
    `src/faultline/evidence/builder.py` computes exact pre/post metric medians, p95s, and robust z-scores, masks UUIDs/IPs/hex/numbers with fixed regexes to count spiking or newly-appearing post-onset log templates, extracts degraded trace edges, normalises component score shares, and populates fixed Python format templates.

13. **What invariants do your Hypothesis property tests verify?**
    `tests/property/test_invariants.py` verifies that (1) arbitrarily permuting metric column order and renaming all services to random tokens produces mathematically identical scores across all deterministic rankers, and (2) injecting up to 50% NaNs, making series constant, or dropping logs/traces never crashes onset estimation or ranking.

14. **How did you keep peak RAM well under the 8 GB target on a 3.4 GB dataset?**
    `load_case_with_truth` (`src/faultline/ingest/loader.py`) loads strictly one case into memory at a time, uses PyArrow column projection on `traces.parquet`, deletes each `IncidentCase` after scoring with periodic `gc.collect()`, and caches only compact `(N_services, 16)` feature matrices for LOSO. Measured peak OS RSS across all 609 cases was **1,730.56 MB** (1.69 GB).

15. **What bug did your data validation catch during downloading?**
    56 RE1, 51 RE2, and 19 RE3 cases initially failed Parquet footer validation (`PAR1` magic bytes missing) due to truncated CDN reads. We added `PAR1` footer verification inside the retry loop of `scripts/download_data.py` and documented the exact `609/735` loaded counts in `results/manifest.json` and `docs/RESULTS.md`.

16. **Why did you commit `docs/EVALUATION_PROTOCOL.md` before running RE2 and RE3?**
    Pre-registering the split roles (RE1 dev, RE2 primary test, RE3 secondary test), metrics, offset shifts, ablations, and anti-tuning policy in git history before running the test suites prevents post-hoc metric selection or silent overfitting on test sets.

17. **How is the API secured for local use?**
    `src/faultline/api/app.py` binds to `127.0.0.1`, validates every case ID against `^[a-z0-9_]{3,64}$` and an in-memory allow-list (blocking path traversal), restricts CORS to local Vite ports, restricts `/api/lab/faults` to loopback clients, and avoids `eval`/`pickle`. See `docs/SECURITY.md` for `pip-audit` and `npm audit` outputs.

18. **How does the live chaos lab work without Docker?**
    `lab/run_lab.py` starts five lightweight FastAPI microservices (`gateway`, `orders`, `inventory`, `payments`, `storage`) plus a controller on `127.0.0.1:8100-8105` in daemon threads, propagates `X-Trace-Id` / `X-Parent-Span-Id` headers, flushes 1-second metrics via `TelemetryCollector`, runs a synthetic load loop, and enforces bounded auto-expiring faults (`<= 120 s`) with a `DELETE /faults` kill switch.

19. **How does the static GitHub Pages demo work without a backend?**
    `scripts/export_demo.py` exports a seeded draw (`seed=2026`) of 12 real RE2/RE3 cases (7 hits, 5 failures) plus `results/eval_summary.json` into `web/public/demo_bundle.json` (893.9 KB). `web/src/api/client.ts` probes `/api/health` and falls back cleanly to static replay mode with an explicit `"Replay of precomputed results"` banner and source commit SHA.

20. **What would you improve next if you had another sprint?**
    (1) Replace the fixed-weight ensemble with a modality-aware gating model (or learned meta-ranker) so log-heavy code faults like RE3 aren't diluted by metric-only weights; (2) calibrate CUSUM onset uncertainty with conformal or bootstrap intervals so onset marginalisation covers genuine onset uncertainty; (3) rerun the full 735/735 repaired dataset end-to-end and add Playwright headless E2E tests in CI.
