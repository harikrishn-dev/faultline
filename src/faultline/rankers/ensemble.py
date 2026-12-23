"""Onset-marginalised ensemble ranker: score(s) = sum_t w(t) * score(s | t)."""

from __future__ import annotations

from faultline.ingest.schema import IncidentCase
from faultline.onset.cusum import OnsetDistribution, estimate_onset
from faultline.rankers.base import (
    AlertCountRanker,
    BaroIQRRanker,
    BaseRanker,
    NSigmaRanker,
    RandomRanker,
    RankingResult,
    sort_service_scores,
)


def _normalize_scores(result: RankingResult) -> dict[str, float]:
    vals = {s.service: max(0.0, s.score) for s in result.scores}
    mx = max(vals.values(), default=0.0)
    if mx <= 1e-12:
        return {k: 0.0 for k in vals}
    return {k: v / mx for k, v in vals.items()}


class OnsetMarginalisedEnsemble(BaseRanker):
    """Multi-modal ensemble marginalised over candidate onset bins.

    Computes: score(s) = sum_{t in top_K} weight(t) * score(s | t),
    where score(s | t) blends normalised BARO-IQR (metrics), GraphPPR (traces + metrics),
    and AlertCount (metrics + logs + traces).
    """

    name = "ensemble_marginalised"

    def __init__(
        self,
        w_baro: float = 0.55,
        w_graph: float = 0.30,
        w_alert: float = 0.15,
        top_k_bins: int = 5,
    ) -> None:
        self.w_baro = w_baro
        self.w_graph = w_graph
        self.w_alert = w_alert
        self.top_k_bins = top_k_bins
        self._baro = BaroIQRRanker()
        from faultline.graph.ppr import GraphPPRRanker
        self._graph = GraphPPRRanker()
        self._alert = AlertCountRanker()

    def _score_at_time(self, case: IncidentCase, t: float) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        baro = _normalize_scores(self._baro.rank(case, t))
        graph = _normalize_scores(self._graph.rank(case, t))
        alert = _normalize_scores(self._alert.rank(case, t))

        combined: dict[str, float] = {}
        comps: dict[str, dict[str, float]] = {}
        for svc in case.services:
            b = self.w_baro * baro.get(svc, 0.0)
            g = self.w_graph * graph.get(svc, 0.0)
            a = self.w_alert * alert.get(svc, 0.0)
            combined[svc] = b + g + a
            comps[svc] = {"baro_iqr": b, "graph_ppr": g, "alert_count": a}
        return combined, comps

    def rank(self, case: IncidentCase, onset: float | OnsetDistribution) -> RankingResult:
        if isinstance(onset, OnsetDistribution):
            bins = onset.top_k_bins(k=self.top_k_bins)
            ref_onset = onset.map_onset_s
            marginalised = True
        else:
            bins = [(float(onset), 1.0)]
            ref_onset = float(onset)
            marginalised = False

        acc_scores = {svc: 0.0 for svc in case.services}
        acc_comps = {
            svc: {"baro_iqr": 0.0, "graph_ppr": 0.0, "alert_count": 0.0} for svc in case.services
        }

        for t, w in bins:
            sc, cp = self._score_at_time(case, t)
            for svc in case.services:
                acc_scores[svc] += w * sc[svc]
                for k in ("baro_iqr", "graph_ppr", "alert_count"):
                    acc_comps[svc][k] += w * cp[svc][k]

        sources = ["metrics"]
        if case.has_logs:
            sources.append("logs")
        if case.has_traces:
            sources.append("traces")

        return RankingResult(
            method=self.name,
            onset_s=ref_onset,
            scores=sort_service_scores(acc_scores, acc_comps),
            metadata={
                "marginalised": marginalised,
                "n_bins_evaluated": len(bins),
                "sources_used": sources,
            },
        )


def get_ranker(method: str, seed: int = 42) -> BaseRanker:
    """Factory returning a ranker instance by canonical method name."""
    registry: dict[str, BaseRanker] = {
        "random": RandomRanker(seed=seed),
        "n_sigma": NSigmaRanker(),
        "baro_iqr": BaroIQRRanker(),
        "alert_count": AlertCountRanker(),
        "graph_ppr": _make_graph_ranker(),
        "ensemble_marginalised": OnsetMarginalisedEnsemble(),
    }
    if method not in registry:
        raise ValueError(f"Unknown ranker method '{method}'. Expected one of {sorted(registry)}")
    return registry[method]


def rank_with_estimated_onset(case: IncidentCase, method: str = "ensemble_marginalised") -> tuple[OnsetDistribution, RankingResult]:
    """Convenience helper: estimate onset from telemetry and run the chosen ranker."""
    dist = estimate_onset(case)
    ranker = get_ranker(method)
    res = ranker.rank(case, dist if method == "ensemble_marginalised" else dist.map_onset_s)
    return dist, res


def _make_graph_ranker() -> BaseRanker:
    from faultline.graph.ppr import GraphPPRRanker
    return GraphPPRRanker()
