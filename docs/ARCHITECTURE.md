# FaultLine — Engineering Architecture

## System Overview

FaultLine is an incident root-cause analysis (RCA) workbench for microservices. Given multi-modal telemetry (metrics, logs, traces) around an incident—**without** the ground-truth fault injection time or label—it:

1. **Estimates fault onset** with uncertainty (`onset`): per-series robust CUSUM (median/MAD from an initial reference segment) aggregated into a probability distribution over 10-second candidate bins.
2. **Ranks likely root-cause services** (`rankers`, `graph`): unified `rank(case, onset)` interface spanning simple statistical baselines, a trace-graph personalised PageRank ranker, leave-one-system-out learned rankers, and an onset-marginalised ensemble.
3. **Synthesises deterministic evidence** (`evidence`): template-driven summaries of changed metrics (before/after values), new log templates, degraded trace edges, and per-component score shares. No LLM is used.
4. **Stress-tests ranking trust** (`trust`): alarm-time offset sweeps (-120 s to +120 s), modality drop-outs (metrics/logs/traces), and seeded Gaussian noise perturbations.
5. **Evaluates rigorously without leakage** (`evaluation`): strict boundary between inference objects (`IncidentCase`, opaque IDs, seeded random window crops) and ground-truth labels (`GroundTruthRecord`, read only inside `evaluation/`).

## Leakage-Free Data Boundary

```
Raw RCAEval case folder (reveals service & fault in name)
   │
   ▼  [ingest/loader.py — single case in memory at a time]
   ├──► IncidentCase (opaque_id="case_0001", cropped metrics/logs/traces, NO inject_time, NO label)
   │       │
   │       ├──► onset.estimate_onset(case)
   │       ├──► rankers.rank(case, onset)
   │       ├──► evidence.build_evidence(case, onset, ranking)
   │       └──► trust.run_trust_lab(case, ...)
   │
   └──► GroundTruthRecord (opaque_id -> true_service, mapped_service, fault, inject_time, crop_meta)
           │
           └──► evaluation/ ONLY (scoring, bootstrap CIs, oracle sweeps)
```

## Module Layout

- `src/faultline/ingest/`: Typed Pydantic/dataclass schemas, parquet loader with column projection, validation (missing cols, gaps, duplicates, units), opaque ID assignment, seeded random cropping (>= 4 min pre-onset).
- `src/faultline/onset/`: Per-series robust CUSUM using median/MAD from the initial reference segment; aggregates change-point evidence into normalised weights over 10 s bins.
- `src/faultline/graph/`: Directed service call graph from trace `parentSpanID -> spanID`; personalised PageRank biased from symptomatic callers toward callees; documented fallback to metric-only anomaly ranking when traces are absent.
- `src/faultline/rankers/`: Common `BaseRanker` interface (`rank(case, onset) -> RankingResult`):
  - `RandomRanker`
  - `NSigmaRanker`
  - `BaroIQRRanker` (robust median/IQR scorer)
  - `AlertCountRanker` (3-sigma metrics, >=3x p95 latency, >=5 & >=3x error logs)
  - `GraphPPRRanker`
  - `LearnedRanker` (Logistic Regression & HistGradientBoosting, leave-one-system-out)
  - `OnsetMarginalisedEnsemble` (`score(s) = sum_t w(t) * score(s | t)`)
- `src/faultline/evidence/`: Deterministic template-based evidence extraction (metric deltas, new log templates, slow/failing trace edges, score decomposition).
- `src/faultline/trust/`: Perturbation harness (alarm offsets -120..+120 s, modality drops, seeded noise).
- `src/faultline/evaluation/`: `-db` service mapping, AC@1/AC@3/Avg@5, onset MAE/median error, 95% cluster bootstrap CIs (`cluster = (system, service, fault)`), paired comparisons vs best simple baseline.
- `src/faultline/report/`: Downloadable Markdown incident report generator.
- `src/faultline/api/`: FastAPI backend bound to `127.0.0.1` by default, strict allow-listed opaque IDs, CORS restriction, local-only lab endpoints.
- `lab/`: Five lightweight FastAPI microservices (`gateway`, `orders`, `inventory`, `payments`, `storage`) launched by `lab/run_lab.py` without Docker, emitting 1 s metrics, structured logs, and propagated trace IDs, with bounded auto-expiring fault injection.
- `web/`: React + TypeScript + Vite workbench with ECharts and Cytoscape.js, supporting live API mode and static precomputed replay mode for GitHub Pages.
