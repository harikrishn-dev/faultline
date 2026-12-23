"""Common ranker interface and simple statistical / heuristic baselines."""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from faultline.ingest.schema import IncidentCase
from faultline.onset.cusum import OnsetDistribution

ERROR_LOG_PATTERN = re.compile(
    r"\b(?:error|err|exception|fail|failed|failure|timeout|timed out|refused|500|502|503|504|panic|fatal)\b",
    re.IGNORECASE,
)


@dataclass
class ServiceScore:
    service: str
    score: float
    components: dict[str, float] = field(default_factory=dict)


@dataclass
class RankingResult:
    method: str
    onset_s: float
    scores: list[ServiceScore]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ranked_services(self) -> list[str]:
        return [s.service for s in self.scores]



def _get_metric_arrays(case: IncidentCase) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    ckey = f"_metric_np_{id(case.metrics)}"
    cached = case.metadata.get(ckey)
    if isinstance(cached, tuple) and len(cached) == 2:
        t_arr: np.ndarray = cached[0]
        m_dict: dict[str, np.ndarray] = cached[1]
        return t_arr, m_dict
    times = case.metrics["time"].to_numpy(dtype=np.float64)
    arrs = {c: case.metrics[c].to_numpy(dtype=np.float64) for c in case.metrics.columns if c != "time"}
    case.metadata[ckey] = (times, arrs)
    return times, arrs

def resolve_onset_s(onset: float | OnsetDistribution) -> float:
    if isinstance(onset, OnsetDistribution):
        return onset.map_onset_s
    return float(onset)


def sort_service_scores(score_map: dict[str, float], components_map: dict[str, dict[str, float]] | None = None) -> list[ServiceScore]:
    """Deterministically sort services by descending score, then ascending service name."""
    comp = components_map or {}
    items = [
        ServiceScore(
            service=svc,
            score=float(val) if np.isfinite(val) else 0.0,
            components=comp.get(svc, {}),
        )
        for svc, val in score_map.items()
    ]
    items.sort(key=lambda s: (-s.score, s.service))
    return items


class BaseRanker(ABC):
    name: str = "base"

    @abstractmethod
    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        """Rank candidate root-cause services given telemetry and an onset estimate."""


class RandomRanker(BaseRanker):
    """Seeded random baseline (floor reference)."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        case_seed = int(hashlib.sha256(f"{self.seed}:{case.opaque_id}".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(case_seed)
        # Sort services first so draw is deterministic per case
        svcs = sorted(case.services)
        vals = rng.random(len(svcs))
        scores = sort_service_scores(dict(zip(svcs, vals, strict=True)))
        return RankingResult(method=self.name, onset_s=onset_s, scores=scores)


class NSigmaRanker(BaseRanker):
    """Classic N-Sigma baseline: max post-onset standardized deviation from pre-onset mean/std."""

    name = "n_sigma"

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        times, arrs = _get_metric_arrays(case)
        pre_mask = times < onset_s
        post_mask = times >= onset_s

        score_map: dict[str, float] = {}
        comp_map: dict[str, dict[str, float]] = {}

        for svc in case.services:
            cols = case.metric_map.get(svc, [])
            best = 0.0
            for col in cols:
                arr = arrs[col]
                pre = arr[pre_mask]
                post = arr[post_mask]
                pre = pre[np.isfinite(pre)]
                post = post[np.isfinite(post)]
                if len(pre) < 2 or len(post) < 1:
                    continue
                mu = float(np.mean(pre))
                sd = float(np.std(pre))
                if sd < 1e-9:
                    # Constant pre-onset series that jumps post-onset
                    delta = float(np.max(np.abs(post - mu)))
                    z = 10.0 if delta > 1e-6 else 0.0
                else:
                    z = float(np.max(np.abs(post - mu)) / sd)
                if np.isfinite(z) and z > best:
                    best = z
            score_map[svc] = best
            comp_map[svc] = {"metrics_n_sigma": best}

        return RankingResult(
            method=self.name,
            onset_s=onset_s,
            scores=sort_service_scores(score_map, comp_map),
            metadata={"sources_used": ["metrics"]},
        )


class BaroIQRRanker(BaseRanker):
    """Robust median/IQR scorer (BARO-style): max post-onset robust deviation per service."""

    name = "baro_iqr"

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        times, arrs = _get_metric_arrays(case)
        pre_mask = times < onset_s
        post_mask = times >= onset_s

        score_map: dict[str, float] = {}
        comp_map: dict[str, dict[str, float]] = {}

        for svc in case.services:
            cols = case.metric_map.get(svc, [])
            best = 0.0
            for col in cols:
                arr = arrs[col]
                pre = arr[pre_mask]
                post = arr[post_mask]
                pre = pre[np.isfinite(pre)]
                post = post[np.isfinite(post)]
                if len(pre) < 3 or len(post) < 1:
                    continue
                med = float(np.median(pre))
                q75, q25 = np.percentile(pre, [75, 25])
                iqr = float(q75 - q25)
                if iqr < 1e-9:
                    mad = float(np.median(np.abs(pre - med))) * 1.4826
                    scale = mad if mad > 1e-9 else float(np.std(pre))
                else:
                    scale = iqr

                if scale < 1e-9:
                    delta = float(np.max(np.abs(post - med)))
                    z = 10.0 if delta > 1e-6 else 0.0
                else:
                    z = float(np.max(np.abs(post - med)) / scale)
                if np.isfinite(z) and z > best:
                    best = z
            score_map[svc] = best
            comp_map[svc] = {"metrics_baro_iqr": best}

        return RankingResult(
            method=self.name,
            onset_s=onset_s,
            scores=sort_service_scores(score_map, comp_map),
            metadata={"sources_used": ["metrics"]},
        )


class AlertCountRanker(BaseRanker):
    """Alert-count heuristic combining metrics (>3 sigma), p95 latency (>=3x), and error logs (>=5 & >=3x)."""

    name = "alert_count"

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        times, arrs = _get_metric_arrays(case)
        pre_mask = times < onset_s
        post_mask = times >= onset_s

        pre_dur = max(1.0, float(onset_s - case.time_start_s))
        post_dur = max(1.0, float(case.time_end_s - onset_s))

        # Precompute error log counts per service if logs exist
        pre_err_logs: dict[str, int] = {}
        post_err_logs: dict[str, int] = {}
        if case.has_logs and case.logs is not None:
            ckey = f"_err_logs_{id(case.logs)}"
            err_df = case.metadata.get(ckey)
            if err_df is None:
                is_err = case.logs["message"].astype(str).str.contains(ERROR_LOG_PATTERN, regex=True, na=False)
                err_df = case.logs.loc[is_err, ["timestamp", "service"]]
                case.metadata[ckey] = err_df
            if not err_df.empty:
                pre_e = err_df[err_df["timestamp"] < onset_s]
                post_e = err_df[err_df["timestamp"] >= onset_s]
                pre_err_logs = pre_e["service"].value_counts().to_dict()
                post_err_logs = post_e["service"].value_counts().to_dict()

        # Precompute trace p95 latency per service if traces exist
        pre_trace_p95: dict[str, float] = {}
        post_trace_p95: dict[str, float] = {}
        if case.has_traces and case.traces is not None:
            pre_tr = case.traces[case.traces["timestamp"] < onset_s]
            post_tr = case.traces[case.traces["timestamp"] >= onset_s]
            if not pre_tr.empty:
                pre_trace_p95 = pre_tr.groupby("service")["duration_ms"].quantile(0.95).to_dict()
            if not post_tr.empty:
                post_trace_p95 = post_tr.groupby("service")["duration_ms"].quantile(0.95).to_dict()

        score_map: dict[str, float] = {}
        comp_map: dict[str, dict[str, float]] = {}

        for svc in case.services:
            metric_alerts = 0
            latency_alerts = 0
            log_alerts = 0
            excess_tiebreak = 0.0

            for col in case.metric_map.get(svc, []):
                arr = arrs[col]
                pre = arr[pre_mask]
                post = arr[post_mask]
                pre = pre[np.isfinite(pre)]
                post = post[np.isfinite(post)]
                if len(pre) < 2 or len(post) < 1:
                    continue
                mu = float(np.mean(pre))
                sd = float(np.std(pre))
                if sd > 1e-9:
                    z = np.abs(post - mu) / sd
                    if int(np.sum(z > 3.0)) >= 3:
                        metric_alerts += 1
                        excess_tiebreak += min(float(np.max(z)), 50.0) * 1e-3
                elif float(np.max(np.abs(post - mu))) > 1e-6:
                    metric_alerts += 1
                    excess_tiebreak += 5e-3

                if "latency" in col.lower():
                    pre_p95 = float(np.percentile(pre, 95))
                    post_p95 = float(np.percentile(post, 95))
                    if post_p95 >= 3.0 * max(pre_p95, 1e-6) and post_p95 > 1e-6:
                        latency_alerts += 1
                        excess_tiebreak += min(post_p95 / max(pre_p95, 1e-6), 20.0) * 1e-3

            # Trace latency >= 3x check
            if svc in post_trace_p95 and svc in pre_trace_p95:
                if post_trace_p95[svc] >= 3.0 * max(pre_trace_p95[svc], 1e-6):
                    latency_alerts += 1

            # Error logs >= 5 and >= 3x rate
            post_cnt = int(post_err_logs.get(svc, 0))
            pre_cnt = int(pre_err_logs.get(svc, 0))
            post_rate = post_cnt / post_dur
            pre_rate = pre_cnt / pre_dur
            if post_cnt >= 5 and post_rate >= 3.0 * max(pre_rate, 1e-6):
                log_alerts += 1
                excess_tiebreak += min(float(post_cnt), 100.0) * 1e-4

            total = float(metric_alerts + latency_alerts + log_alerts) + excess_tiebreak
            score_map[svc] = total
            comp_map[svc] = {
                "metric_alerts": float(metric_alerts),
                "latency_alerts": float(latency_alerts),
                "log_alerts": float(log_alerts),
            }

        sources = ["metrics"]
        if case.has_logs:
            sources.append("logs")
        if case.has_traces:
            sources.append("traces")

        return RankingResult(
            method=self.name,
            onset_s=onset_s,
            scores=sort_service_scores(score_map, comp_map),
            metadata={"sources_used": sources},
        )
