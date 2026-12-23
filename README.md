# FaultLine

**An incident root-cause analysis workbench for microservices.**

Given metrics, logs, and traces around a microservice failure—**without** the true fault injection time—FaultLine:
1. **Estimates when the fault began** with an 80% uncertainty band (per-series robust CUSUM aggregated into 10-second bins).
2. **Ranks likely root-cause services** across 8 methods (statistical baselines, trace call-graph personalised PageRank, leave-one-system-out learned rankers, and an onset-marginalised ensemble).
3. **Synthesises deterministic evidence** (before/after metric deltas, spiking/new log templates, degraded trace edges, and score shares — **no LLM**).
4. **Stress-tests ranking trust** under alarm-time shifts (`-120 s` to `+120 s`), dropped modalities, and seeded Gaussian noise.

> No novelty or state-of-the-art claims. Every number below comes directly from `results/eval_summary.json` and `results/perf_benchmark.json`. Negative results are reported plainly.

---

## Key Empirical Findings (RCAEval, n = 609 loaded cases)

Evaluated across **RE1** (dev, metrics-only, n = 319), **RE2** (primary test, multi-modal, n = 219), and **RE3** (secondary test, code-level faults F1–F5, n = 71) with seeded random window cropping (`crop_seed = 42`, keeping >= 4 min pre-onset) and 95% cluster bootstrap intervals (`B = 1000`, `cluster = (system, service, fault)`). See [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) and [`docs/RESULTS.md`](docs/RESULTS.md).

### 1. Primary Test Set — RE2 (Estimated Onset, n = 219)

| Method | AC@1 (95% CI) | AC@3 | Avg@5 (95% CI) | Paired Δ AC@1 vs `baro_iqr` | Median / p95 Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `learned_logreg` (LOSO) | **0.858** [0.799, 0.915] | 0.918 | 0.910 [0.863, 0.955] | +0.069 (p=0.012) | 10.4 / 82.8 |
| `learned_gbdt` (LOSO) | 0.849 [0.789, 0.907] | 0.941 | **0.921** [0.880, 0.956] | +0.059 (p=0.014) | 13.6 / 85.9 |
| `n_sigma` | 0.817 [0.745, 0.885] | 0.927 | 0.915 [0.874, 0.951] | +0.027 (p=0.132) | 12.1 / 96.3 |
| `graph_ppr` | 0.808 [0.739, 0.870] | 0.941 | 0.914 [0.875, 0.947] | +0.018 (p=0.048) | 139.9 / 525.0 |
| `ensemble_marginalised` | 0.804 [0.734, 0.868] | **0.954** | 0.920 [0.881, 0.951] | +0.014 (p=0.098) | 377.2 / 1,708.3 |
| `baro_iqr` | 0.790 [0.718, 0.857] | 0.931 | 0.905 [0.865, 0.939] | baseline | 16.1 / 122.6 |
| `alert_count` | 0.726 [0.656, 0.795] | 0.945 | 0.899 [0.865, 0.929] | -0.064 (p=0.150) | 195.3 / 2,601.6 |
| `random` | 0.064 [0.032, 0.101] | 0.251 | 0.250 [0.197, 0.299] | -0.726 (p<0.001) | 10.2 / 84.4 |

### 2. Late-Alarm Collapse on RE2 (AC@1 vs True Onset Offset)

| Alarm Offset | `n_sigma` | `baro_iqr` | `ensemble_marginalised` |
| ---: | :---: | :---: | :---: |
| `-60 s` (early) | 0.863 | 0.827 | 0.827 |
| `0 s` (oracle) | 0.858 | 0.836 | 0.836 |
| `+30 s` (late) | **0.575** | 0.836 | **0.845** |
| `+60 s` (late) | **0.160** | 0.845 | **0.854** |
| `+120 s` (late) | **0.096** | **0.781** | 0.776 |

When alarms fire 60–120 s late, non-robust `n_sigma` collapses because post-fault spikes contaminate the pre-onset mean and standard deviation, while robust median/IQR (`baro_iqr`) and `ensemble_marginalised` retain **0.845–0.854** AC@1 at `+60 s`.

### 3. Honest Negative & Nuanced Results
- **Onset marginalisation tied point-MAP evaluation**: On both RE2 (`0.804` vs `0.804` AC@1) and RE3 (`0.704` vs `0.704`), marginalising over top-5 CUSUM bins did not improve accuracy over the MAP bin alone.
- **Ensemble lost on code-level faults (RE3, n = 71)**: Both LOSO `learned_gbdt` (**0.845** AC@1, p=0.020 vs `baro_iqr`) and `alert_count` (**0.803** est / **0.944** oracle) beat `ensemble_marginalised` (`0.704`), because code faults trigger strong error-log bursts under-weighted by the fixed ensemble.
- **Systems repeat across suites**: Online Boutique, Sock Shop, and Train Ticket appear in RE1, RE2, and RE3 (see [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md)).

---

## Quick Start (Windows 11 PowerShell & Linux/macOS)

### Windows 11 (PowerShell)
```powershell
git clone https://github.com/harikrishn-dev/faultline.git
cd faultline
.\tasks.ps1 setup      # creates .venv, installs Python + Node deps
.\tasks.ps1 test       # runs unit, property, leakage, API, and live lab tests (no dataset download)
.\tasks.ps1 sample     # downloads a 15-case RE2 sample with SHA-256 verification
.\tasks.ps1 api        # starts FastAPI on 127.0.0.1:8000
# In a second terminal:
.\tasks.ps1 web        # starts React + Vite workbench on 127.0.0.1:5173
# Optional toy chaos lab (no Docker required):
.\tasks.ps1 lab        # starts 5 local FastAPI services on 127.0.0.1:8100-8105
```

### Linux / macOS
```bash
git clone https://github.com/harikrishn-dev/faultline.git
cd faultline
make install
make test
make api   # terminal 1
make web   # terminal 2
```

---

## Performance & Resource Profile

Measured on the Linux x86_64 evaluation VM (Intel Xeon Platinum 8481C, 2 vCPUs, 7.8 GiB RAM, Python 3.11.2) — see `results/perf_benchmark.json` and `results/eval_summary.json`:
- **Peak OS RSS RAM (full RE1+RE2+RE3 evaluation)**: **1,730.56 MB** (1.69 GB, target < 8 GB)
- **End-to-end single-case latency (onset + ensemble + evidence + 16-probe trust lab, synthetic)**: **229.78 ms** median / **248.98 ms** p95
- **Full evaluation wall time (609 loaded cases)**: **1,581.76 s** (RE1: 285.67 s, RE2: 1,123.15 s, RE3: 172.94 s)
- **Production UI bundle (`web/dist/assets`)**: **1,546.47 KB** raw (**516.35 KB** gzip JS + 1.28 KB gzip CSS)
- **Test coverage**: **94%** line coverage on `src/faultline` (22 tests: unit, Hypothesis property, leakage, API integration, and live lab)

---

## Repository Structure

```text
faultline/
  src/faultline/
    ingest/        # Typed schemas, Parquet loader, validation, opaque IDs, seeded cropping
    onset/         # Vectorised robust CUSUM onset estimator (10 s bins)
    graph/         # DuckDB trace call-graph builder + personalised PageRank (+ fallback)
    rankers/       # Random, N-Sigma, BARO-IQR, AlertCount, Learned (LOSO), Ensemble
    evidence/      # Deterministic metric/log/trace evidence templates (no LLM)
    trust/         # Alarm-offset, modality-dropout, and seeded noise stress lab
    evaluation/    # -db owner mapping, AC@k/Avg@5, 95% cluster bootstrap & paired tests
    report/        # Downloadable Markdown incident report generator
    api/           # FastAPI backend (127.0.0.1 default, allow-listed opaque IDs)
  lab/             # 5-service toy FastAPI chaos lab (run_lab.py, no Docker required)
  web/             # React + TypeScript + Vite + ECharts + Cytoscape.js workbench
  tests/           # unit/, property/, integration/, leakage/, fixtures/
  scripts/         # download_data.py, run_eval.py, export_demo.py, benchmark_perf.py
  results/         # Committed eval_summary.json, eval_cases.csv, perf_benchmark.json, manifest.json
  docs/            # ARCHITECTURE, EVALUATION_PROTOCOL, RESULTS, LIMITATIONS, DECISIONS, SECURITY, DEMO_SCRIPT, INTERVIEW
```

---

## Attribution & License

- **FaultLine code**: MIT License (`LICENSE`), Copyright (c) 2026 Harikrishnaa S (`harikrishn-dev`).
- **RCAEval dataset** (not committed; downloaded via `scripts/download_data.py`): MIT License — Luan Pham, Huong Ha, Hongyu Zhang, *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems*, arXiv:2412.17015 / WWW 2025. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
