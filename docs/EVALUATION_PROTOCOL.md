# FaultLine — Pre-Registered Evaluation Protocol

> Committed prior to running any evaluation on the primary test set (`RE2`) or secondary test set (`RE3`).

## 1. Dataset Splits & Leakage Controls

Source: **RCAEval** Parquet mirror (`phamquiluan/RCAEval`, MIT License; Pham et al., arXiv:2412.17015).

| Split | Role | Cases | Systems | Modalities |
| :--- | :--- | ---: | :--- | :--- |
| **RE1** | Development & tuning | 375 | Online Boutique (`ob`), Sock Shop (`ss`), Train Ticket (`tt`) | Metrics only |
| **RE2** | Primary test set (frozen) | 270 | `ob` (90), `ss` (90), `tt` (90) | Metrics + logs (`ob`, `ss`, 89/90 `tt`) + traces (`ob`, `tt`; none for `ss`) |
| **RE3** | Secondary test set (code-level faults F1–F5) | 90 | `ob` (30), `ss` (30), `tt` (30) | Metrics + logs (`ob`, `ss`, `tt`) + traces (`ob`, `tt`; none for `ss`) |

**Shared-system limitation**: The same three microservice systems (`ob`, `ss`, `tt`) appear across RE1, RE2, and RE3. Therefore RE2 and RE3 measure generalisation to new fault runs, multi-modal telemetry, and code-level faults—not to unseen microservice topologies. Learned rankers are evaluated strictly via **Leave-One-System-Out (LOSO)** cross-validation (`ob`, `ss`, `tt`) so no model is ever scored on a system it trained on.

**Anti-leakage rules**:
1. Raw case folder names are replaced at ingestion with opaque IDs (`fl_<suite>_<sha256[:10]>`).
2. `IncidentCase` contains zero ground-truth fields (`inject_time`, `root_cause_service`, `fault`, `raw_case_name`).
3. Every case window is randomly cropped with a deterministic seed (`crop_seed = 42`), retaining at least 240 s (4 min) before true `inject_time` and between 240 s and 600 s on each side, destroying midpoint leakage.
4. Only `src/faultline/evaluation/` reads `GroundTruthRecord`.

## 2. Service Mapping for Scoring

Matching RCAEval's evaluation convention, database containers ending in `-db` (e.g., `carts-db` -> `carts`, `orders-db` -> `orders`, `catalogue-db` -> `catalogue`, `user-db` -> `user`) are mapped to their owning service **only during scoring** (deduplicating while preserving highest rank).

## 3. Methods Evaluated

All rankers implement `rank(case, onset) -> RankingResult`:
1. `random` (seeded floor baseline)
2. `n_sigma` (classic mean/std Z-score baseline)
3. `baro_iqr` (robust median/IQR scorer)
4. `alert_count` (3-sigma metrics, >=3x p95 latency, >=5 & >=3x error logs)
5. `graph_ppr` (trace call-graph personalised PageRank; explicit fallback to `baro_iqr` when traces are absent)
6. `learned_logreg` (LOSO Logistic Regression on 16 service-order/name-invariant features)
7. `learned_gbdt` (LOSO HistGradientBoostingClassifier on the same 16 features)
8. `ensemble_marginalised` (`score(s) = sum_t w(t) * score(s | t)` over top-5 10 s onset bins)

## 4. Onset Regimes & Offset Stress Curves

Every ranker is evaluated under:
- **Oracle (true onset)**: `t = inject_time` (clearly labelled `oracle` — upper-bound diagnostic only, unavailable in production).
- **Shifted oracle**: `t = inject_time + delta` for `delta in {-120, -60, -30, +30, +60, +120}` seconds.
- **Estimated onset**: `t ~ estimate_onset(case)` using only telemetry (robust CUSUM over 10 s bins).

## 5. Metrics & Statistical Inference

- **Ranking accuracy**: `AC@1`, `AC@3`, `Avg@5 = mean(AC@1, AC@2, AC@3, AC@4, AC@5)`.
- **Onset estimation error**: MAE, median absolute error, p90 absolute error, and mean signed bias (seconds) against true `inject_time`.
- **Runtime**: median and p95 per-case inference time (milliseconds).
- **Breakdowns**: pooled, per system (`ob`, `ss`, `tt`), and per fault type.
- **Confidence intervals**: 95% **cluster bootstrap** intervals (`B = 1000`, seed `42`) with `cluster = (system, mapped_root_cause_service, fault)`.
- **Paired comparisons**: Paired cluster bootstrap (`B = 1000`) comparing each method against the best simple baseline (`baro_iqr` or `n_sigma` as determined on RE1), reporting delta, 95% CI, and two-sided p-value.

## 6. Ablations (RE2)

- **Modalities**: `metrics_only`, `metrics + logs`, `metrics + traces`, `all_available`.
- **Onset marginalisation**: `ensemble_marginalised` (marginalised over `OnsetDistribution`) vs `ensemble_point` (evaluated at MAP onset point only).

## 7. Sanity Checks & Anti-Tuning Policy

- Preprint reference: N-Sigma achieves ~0.80 AC@1 on RE2 with true onset (different cropping/windowing setup; not a target). A large negative gap triggers bug investigation; a score far above simple baselines triggers leakage investigation.
- After the first test run on RE2 and RE3, **no hyperparameter tuning** is performed on RE2 or RE3. Any bug fix is logged in `docs/DECISIONS.md` and all suites are rerun from scratch.
- Negative results are reported plainly without spin.
