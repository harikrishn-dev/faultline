"""Deterministic evidence synthesis using computed telemetry deltas and fixed templates (no LLM)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from faultline.graph.ppr import build_service_graph
from faultline.ingest.schema import IncidentCase
from faultline.rankers.base import RankingResult

# Regex masks for deterministic log template extraction
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_IP_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{12,}\b")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def mask_log_template(message: str) -> str:
    """Convert raw log message into a deterministic masked template."""
    s = _UUID_RE.sub("<UUID>", message)
    s = _IP_RE.sub("<IP>", s)
    s = _HEX_RE.sub("<HEX>", s)
    s = _NUM_RE.sub("<NUM>", s)
    return " ".join(s.split())[:160]


@dataclass
class MetricChange:
    metric: str
    pre_median: float
    post_median: float
    post_p95: float
    robust_z: float
    pct_change: float


@dataclass
class LogTemplateChange:
    template: str
    pre_count: int
    post_count: int
    is_new_post_onset: bool


@dataclass
class TraceEdgeChange:
    caller: str
    callee: str
    pre_p95_ms: float
    post_p95_ms: float
    latency_ratio: float
    post_error_rate: float


@dataclass
class ServiceEvidence:
    service: str
    rank: int
    score: float
    component_shares: dict[str, float] = field(default_factory=dict)
    changed_metrics: list[MetricChange] = field(default_factory=list)
    new_log_templates: list[LogTemplateChange] = field(default_factory=list)
    degraded_trace_edges: list[TraceEdgeChange] = field(default_factory=list)
    summary: str = ""


def build_evidence(
    case: IncidentCase,
    ranking: RankingResult,
    top_k: int = 5,
) -> list[ServiceEvidence]:
    """Build deterministic evidence objects for the top-k ranked suspect services."""
    onset_s = ranking.onset_s
    times = case.metrics["time"].to_numpy(dtype=np.float64)
    pre_mask = times < onset_s
    post_mask = times >= onset_s

    _, edge_stats = build_service_graph(case, onset_s)

    evidences: list[ServiceEvidence] = []
    for idx, sc in enumerate(ranking.scores[:top_k], start=1):
        svc = sc.service

        # 1. Metric changes
        m_changes: list[MetricChange] = []
        for col in case.metric_map.get(svc, []):
            arr = case.metrics[col].to_numpy(dtype=np.float64)
            pre = arr[pre_mask]
            post = arr[post_mask]
            pre = pre[np.isfinite(pre)]
            post = post[np.isfinite(post)]
            if len(pre) < 3 or len(post) < 1:
                continue
            pre_med = float(np.median(pre))
            post_med = float(np.median(post))
            post_p95 = float(np.percentile(post, 95))
            q75, q25 = np.percentile(pre, [75, 25])
            scale = float(q75 - q25) or (float(np.median(np.abs(pre - pre_med))) * 1.4826) or float(np.std(pre))
            z = (
                float(np.max(np.abs(post - pre_med)) / scale)
                if scale > 1e-9
                else (10.0 if float(np.max(np.abs(post - pre_med))) > 1e-6 else 0.0)
            )
            pct = ((post_med - pre_med) / max(abs(pre_med), 1e-6)) * 100.0
            m_changes.append(
                MetricChange(
                    metric=col.split("_", 1)[1] if "_" in col else col,
                    pre_median=round(pre_med, 4),
                    post_median=round(post_med, 4),
                    post_p95=round(post_p95, 4),
                    robust_z=round(min(z, 999.0), 2),
                    pct_change=round(max(min(pct, 9999.0), -999.0), 1),
                )
            )
        m_changes.sort(key=lambda m: m.robust_z, reverse=True)
        top_metrics = m_changes[:4]

        # 2. New / spiking log templates
        log_changes: list[LogTemplateChange] = []
        if case.has_logs and case.logs is not None:
            svc_logs = case.logs[case.logs["service"] == svc]
            if not svc_logs.empty:
                # Sample up to 5000 logs for fast deterministic templating
                if len(svc_logs) > 5000:
                    svc_logs = svc_logs.iloc[:: max(1, len(svc_logs) // 5000)]
                templates = svc_logs["message"].astype(str).map(mask_log_template)
                pre_t = templates[svc_logs["timestamp"] < onset_s].value_counts().to_dict()
                post_t = templates[svc_logs["timestamp"] >= onset_s].value_counts().to_dict()
                for tmpl, p_cnt in post_t.items():
                    pr_cnt = int(pre_t.get(tmpl, 0))
                    is_new = pr_cnt == 0 and int(p_cnt) >= 2
                    if is_new or (int(p_cnt) >= 5 and int(p_cnt) >= 3 * max(pr_cnt, 1)):
                        log_changes.append(
                            LogTemplateChange(
                                template=str(tmpl),
                                pre_count=pr_cnt,
                                post_count=int(p_cnt),
                                is_new_post_onset=is_new,
                            )
                        )
                log_changes.sort(key=lambda x: (x.is_new_post_onset, x.post_count), reverse=True)
        top_logs = log_changes[:3]

        # 3. Degraded trace edges touching this service as callee
        trace_changes = [
            TraceEdgeChange(
                caller=es.caller,
                callee=es.callee,
                pre_p95_ms=round(es.pre_p95_ms, 2),
                post_p95_ms=round(es.post_p95_ms, 2),
                latency_ratio=round(es.latency_ratio, 2),
                post_error_rate=round(es.post_error_rate, 4),
            )
            for es in edge_stats
            if es.callee == svc and (es.latency_ratio >= 1.5 or es.post_error_rate > 0.01)
        ]
        trace_changes.sort(key=lambda e: (e.post_error_rate, e.latency_ratio), reverse=True)
        top_traces = trace_changes[:3]

        # 4. Component shares (normalized to sum to 1.0)
        comp_sum = sum(max(0.0, v) for v in sc.components.values())
        if comp_sum > 1e-12:
            shares = {k: round(max(0.0, v) / comp_sum, 3) for k, v in sc.components.items()}
        else:
            shares = {"total": 1.0}

        # 5. Fixed-template summary sentence (no LLM)
        parts = [f"Rank #{idx} ({svc}, score {sc.score:.3f})."]
        if top_metrics:
            m0 = top_metrics[0]
            parts.append(
                f"Largest metric shift: {m0.metric} moved from median {m0.pre_median:.3g} "
                f"to {m0.post_median:.3g} (p95 {m0.post_p95:.3g}, robust z={m0.robust_z:.1f})."
            )
        if top_logs:
            parts.append(
                f"Observed {len(top_logs)} spiking/new log template(s), led by "
                f"{top_logs[0].post_count} post-onset occurrences (vs {top_logs[0].pre_count} pre-onset)."
            )
        if top_traces:
            t0 = top_traces[0]
            parts.append(
                f"Trace edge {t0.caller} -> {t0.callee} p95 latency changed from "
                f"{t0.pre_p95_ms:.1f} ms to {t0.post_p95_ms:.1f} ms ({t0.latency_ratio:.1f}x, "
                f"error rate {t0.post_error_rate * 100:.1f}%)."
            )
        if not top_metrics and not top_logs and not top_traces:
            parts.append("No strong telemetry deviation detected above baseline thresholds.")

        evidences.append(
            ServiceEvidence(
                service=svc,
                rank=idx,
                score=round(sc.score, 4),
                component_shares=shares,
                changed_metrics=top_metrics,
                new_log_templates=top_logs,
                degraded_trace_edges=top_traces,
                summary=" ".join(parts),
            )
        )

    return evidences
