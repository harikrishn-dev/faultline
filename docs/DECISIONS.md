# Architectural & Engineering Decisions

All decisions made autonomously during implementation are recorded here with rationale.

## D-001: Parquet Mirror as Primary Data Source
- **Decision**: Use the HuggingFace Parquet mirror (`phamquiluan/RCAEval`, MIT license) as the default download source in `scripts/download_data.py`, with per-file SHA-256 checksums recorded in a local manifest and HTTP Range/existence resume.
- **Rationale**: Verified 735 cases (`RE1`: 375, `RE2`: 270, `RE3`: 90) matching Zenodo counts, with columnar Parquet allowing PyArrow column projection on `traces.parquet` (10–26 MB/case) to keep peak RAM well under 8 GB.

## D-002: Service Name Normalisation & `-db` Mapping
- **Decision**:
  1. During ingestion, parse metric columns `<service>_<metric>` by splitting on the first underscore (`_`), since RCAEval service names use hyphens (`-`) and never underscores.
  2. In Online Boutique traces, normalise `frontendservice` -> `frontend` when `frontend` is present in metrics so trace edges align with metric services.
  3. During **evaluation scoring only**, map database services ending in `-db` (e.g., `carts-db` -> `carts`, `orders-db` -> `orders`, `catalogue-db` -> `catalogue`, `user-db` -> `user`) to their owner service, matching RCAEval's evaluation convention.
- **Rationale**: Prevents penalising rankers that correctly pinpoint a service's dedicated database container while keeping raw service names visible in the investigation UI.

## D-003: Seeded Random Window Cropping
- **Decision**: For every case, draw a seeded random pre-onset duration `pre_s ~ Uniform(240, min(available_pre, 600))` and post-onset duration `post_s ~ Uniform(240, min(available_post, 600))` (at least 4 minutes before true onset, and at least 4 minutes after). Crop metrics, logs, and traces to `[inject_time - pre_s, inject_time + post_s]` BEFORE constructing `IncidentCase`.
- **Rationale**: In raw RCAEval, `inject_time` sits at the exact midpoint of every window (50% mark). Random cropping destroys midpoint leakage so no onset estimator or ranker can cheat by assuming the middle of the window is the fault time.

## D-004: Opaque Case IDs & Evaluation Boundary
- **Decision**: Replace raw folder names (e.g., `re2ob_checkoutservice_cpu_1`) with deterministic opaque IDs (`fl_<suite>_<sha256_prefix_8>`) at ingestion. `IncidentCase` carries zero ground-truth fields (`inject_time`, `root_cause_service`, `fault`, `raw_case_name`). The mapping table lives exclusively in `evaluation/ground_truth.py`.
- **Rationale**: Enforces Hard Rule 3 structurally and enables automated leakage tests (`tests/leakage/`) that inspect every field and nested attribute of `IncidentCase`.

## D-005: Trace-Absent Fallback for Graph Ranker
- **Decision**: Sock Shop (`RE2-SS`, `RE3-SS`) and all of `RE1` have no trace files (`has_traces=False`). When traces are absent or empty, `GraphPPRRanker` explicitly records `fallback_used="baro_iqr_no_traces"` in its metadata and falls back to the robust median/IQR metric anomaly scores rather than returning zeros or crashing.
- **Rationale**: Keeps the ranker interface uniform across all 735 cases while making the fallback transparent in evidence and ablation tables.

## D-006: Onset Estimator Design (Robust CUSUM + 10 s Bins)
- **Decision**: Use the first 120 seconds (2 minutes) of each cropped window as the initial reference segment (guaranteed pre-onset since cropping retains >= 240 s before true onset). Compute per-series median and MAD (with IQR/std fallback when MAD == 0) and run two-sided robust CUSUM (`k = 0.5 * sigma`). Aggregate normalised positive CUSUM exceedance across series into 10-second candidate bins via softmax with temperature tuned only on RE1.
- **Rationale**: Robust to spikes/outliers, requires no ground-truth `inject_time`, and naturally produces a discrete probability distribution `w(t)` for onset marginalisation.

## D-007: Distinct Feature Set vs Existing Portfolio (`pipepulse`, `evalguard`)
- **Decision**: Avoid repeating medallion ETL contracts/PSI drift (`pipepulse`) or LLM/RAG guardrails (`evalguard`). FaultLine focuses strictly on microservice observability telemetry (metrics, logs, traces), change-point onset estimation, graph-based and learned RCA ranking, and trust perturbation analysis, with zero LLM calls.

## D-008: Publishing via GitHub MCP + Local Git
- **Decision**: Maintain full local git history with per-milestone commits in `/working_dir/.../faultline` and publish to `https://github.com/harikrishn-dev/faultline` (public) via the authenticated GitHub MCP server, verifying with `git ls-remote` and fresh clone tests.
