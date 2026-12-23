"""Service call graph construction from traces and personalised PageRank ranker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import networkx as nx
import numpy as np

from faultline.ingest.schema import IncidentCase
from faultline.onset.cusum import OnsetDistribution
from faultline.rankers.base import (
    BaroIQRRanker,
    BaseRanker,
    RankingResult,
    resolve_onset_s,
    sort_service_scores,
)


@dataclass
class EdgeStats:
    caller: str
    callee: str
    call_count: int
    pre_p95_ms: float
    post_p95_ms: float
    latency_ratio: float
    post_error_rate: float


def build_service_graph(case: IncidentCase, onset_s: float) -> tuple[nx.DiGraph, list[EdgeStats]]:
    """Build directed service call graph (caller -> callee) from trace parentSpanID -> spanID."""
    g = nx.DiGraph()
    for svc in case.services:
        g.add_node(svc)

    if not case.has_traces or case.traces is None or case.traces.empty:
        return g, []

    tr = case.traces
    cache_key = f"_edges_cache_{id(tr)}"
    edges_df = case.metadata.get(cache_key)
    if edges_df is None:
        # Fast vectorized parent->child span join using DuckDB
        con = duckdb.connect()
        con.register("tr_view", tr)
        edges_df = con.execute(
            """
            SELECT p.service AS caller,
                   c.service AS callee,
                   CAST(c.timestamp AS DOUBLE) AS timestamp,
                   CAST(c.duration_ms AS DOUBLE) AS duration_ms,
                   CASE WHEN c.status_code != 0 THEN 1.0 ELSE 0.0 END AS is_error
            FROM tr_view c
            JOIN (SELECT span_id, ANY_VALUE(service) AS service FROM tr_view GROUP BY span_id) p
              ON c.parent_span_id = p.span_id
            WHERE p.service != c.service
            """
        ).df()
        con.close()
        if edges_df.empty:
            case.metadata[cache_key] = edges_df
            return g, []
        case.metadata[cache_key] = edges_df
    if edges_df.empty:
        return g, []

    edge_stats: list[EdgeStats] = []
    for (caller, callee), grp in edges_df.groupby(["caller", "callee"]):
        pre = grp[grp["timestamp"] < onset_s]
        post = grp[grp["timestamp"] >= onset_s]
        pre_p95 = float(np.percentile(pre["duration_ms"], 95)) if len(pre) else 0.0
        post_p95 = float(np.percentile(post["duration_ms"], 95)) if len(post) else pre_p95
        lat_ratio = post_p95 / max(pre_p95, 1.0) if post_p95 > 0 else 1.0
        err_rate = float(post["is_error"].mean()) if len(post) else 0.0

        # Edge weight emphasises degraded downstream calls
        weight = 1.0 + max(0.0, min(lat_ratio - 1.0, 20.0)) + 10.0 * err_rate
        g.add_edge(str(caller), str(callee), weight=weight, calls=int(len(grp)))
        edge_stats.append(
            EdgeStats(
                caller=str(caller),
                callee=str(callee),
                call_count=int(len(grp)),
                pre_p95_ms=pre_p95,
                post_p95_ms=post_p95,
                latency_ratio=lat_ratio,
                post_error_rate=err_rate,
            )
        )

    return g, edge_stats


class GraphPPRRanker(BaseRanker):
    """Personalised PageRank on the trace call graph from symptomatic callers toward callees.

    Documented fallback: when traces are unavailable or contain no inter-service edges,
    falls back explicitly to BaroIQRRanker and records metadata['fallback_used'].
    """

    name = "graph_ppr"

    def __init__(self, alpha: float = 0.85, ppr_weight: float = 0.5) -> None:
        self.alpha = alpha
        self.ppr_weight = ppr_weight
        self._baro = BaroIQRRanker()

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        onset_s = resolve_onset_s(onset)
        baro_res = self._baro.rank(case, onset_s)
        baro_map = {s.service: s.score for s in baro_res.scores}

        g, edge_stats = build_service_graph(case, onset_s)
        if g.number_of_edges() == 0:
            return RankingResult(
                method=self.name,
                onset_s=onset_s,
                scores=baro_res.scores,
                metadata={
                    "sources_used": ["metrics"],
                    "fallback_used": "baro_iqr_no_traces",
                    "n_edges": 0,
                },
            )

        # Build personalization vector biased toward symptomatic nodes
        nodes = list(g.nodes())
        raw_anom = {n: max(baro_map.get(n, 0.0), 0.0) for n in nodes}
        # Boost callees with severe trace latency/error spikes
        trace_boost: dict[str, float] = {n: 0.0 for n in nodes}
        for es in edge_stats:
            if es.callee in trace_boost:
                trace_boost[es.callee] = max(
                    trace_boost[es.callee],
                    max(0.0, es.latency_ratio - 1.0) + 10.0 * es.post_error_rate,
                )

        combined_seed = {n: raw_anom[n] + trace_boost[n] for n in nodes}
        total_seed = sum(combined_seed.values())
        if total_seed <= 1e-9:
            personalization = {n: 1.0 / len(nodes) for n in nodes}
        else:
            personalization = {n: combined_seed[n] / total_seed for n in nodes}

        try:
            ppr = nx.pagerank(
                g,
                alpha=self.alpha,
                personalization=personalization,
                weight="weight",
                max_iter=100,
            )
        except nx.PowerIterationFailedConvergence:
            ppr = personalization

        # Normalize both PPR and local anomaly scores to [0, 1] over case.services
        max_ppr = max((ppr.get(s, 0.0) for s in case.services), default=1.0) or 1.0
        max_anom = max((combined_seed.get(s, 0.0) for s in case.services), default=1.0) or 1.0

        score_map: dict[str, float] = {}
        comp_map: dict[str, dict[str, float]] = {}
        for svc in case.services:
            p_norm = float(ppr.get(svc, 0.0)) / max_ppr
            a_norm = float(combined_seed.get(svc, 0.0)) / max_anom
            final = self.ppr_weight * p_norm + (1.0 - self.ppr_weight) * a_norm
            score_map[svc] = final
            comp_map[svc] = {
                "graph_ppr": self.ppr_weight * p_norm,
                "local_anomaly": (1.0 - self.ppr_weight) * a_norm,
            }

        meta: dict[str, Any] = {
            "sources_used": ["metrics", "traces"],
            "fallback_used": None,
            "n_edges": g.number_of_edges(),
        }
        return RankingResult(
            method=self.name,
            onset_s=onset_s,
            scores=sort_service_scores(score_map, comp_map),
            metadata=meta,
        )
