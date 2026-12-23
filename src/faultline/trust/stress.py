"""Trust lab: stress-test ranking stability under alarm offsets, dropped modalities, and noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from faultline.ingest.schema import IncidentCase
from faultline.rankers.base import BaseRanker, RankingResult
from faultline.rankers.ensemble import get_ranker

DEFAULT_OFFSETS_S: tuple[int, ...] = (-120, -60, -30, 0, 30, 60, 120)
DEFAULT_NOISE_LEVELS: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)


@dataclass
class OffsetProbe:
    offset_s: int
    effective_onset_s: float
    top1_service: str
    top3_services: list[str]
    baseline_top1_rank: int
    rank_correlation: float


@dataclass
class ModalityProbe:
    config: str
    sources: list[str]
    top1_service: str
    top3_services: list[str]
    baseline_top1_rank: int


@dataclass
class NoiseProbe:
    noise_sigma: float
    seed: int
    top1_service: str
    top3_services: list[str]
    baseline_top1_rank: int


@dataclass
class TrustLabReport:
    opaque_id: str
    method: str
    base_onset_s: float
    baseline_top1: str
    offset_sweep: list[OffsetProbe]
    modality_ablation: list[ModalityProbe]
    noise_sweep: list[NoiseProbe]


def _spearman_rank_corr(order_a: list[str], order_b: list[str]) -> float:
    if len(order_a) < 2:
        return 1.0
    pos_a = {s: i for i, s in enumerate(order_a)}
    pos_b = {s: i for i, s in enumerate(order_b)}
    common = [s for s in order_a if s in pos_b]
    if len(common) < 2:
        return 0.0
    ra = np.array([pos_a[s] for s in common], dtype=np.float64)
    rb = np.array([pos_b[s] for s in common], dtype=np.float64)
    if float(np.std(ra)) < 1e-9 or float(np.std(rb)) < 1e-9:
        return 1.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _clone_case_with_sources(
    case: IncidentCase,
    keep_metrics: bool = True,
    keep_logs: bool = True,
    keep_traces: bool = True,
    noise_sigma: float = 0.0,
    seed: int = 42,
) -> IncidentCase:
    metrics = case.metrics.copy()
    if not keep_metrics:
        # Neutralize metric variation while preserving timestamps & schema
        for col in metrics.columns:
            if col != "time":
                metrics[col] = 0.0
    elif noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        for col in metrics.columns:
            if col == "time":
                continue
            vals = metrics[col].to_numpy(dtype=np.float64)
            sd = float(np.nanstd(vals))
            if sd > 1e-9:
                metrics[col] = vals + rng.normal(0.0, noise_sigma * sd, size=len(vals))

    return IncidentCase(
        opaque_id=case.opaque_id,
        suite=case.suite,
        system=case.system,
        services=list(case.services),
        time_start_s=case.time_start_s,
        time_end_s=case.time_end_s,
        metrics=metrics,
        metric_map=case.metric_map,
        logs=case.logs if keep_logs else None,
        traces=case.traces if keep_traces else None,
        validation=case.validation,
        metadata=dict(case.metadata),
    )


def run_trust_lab(
    case: IncidentCase,
    base_onset_s: float,
    method: str = "ensemble_marginalised",
    offsets_s: tuple[int, ...] = DEFAULT_OFFSETS_S,
    noise_levels: tuple[float, ...] = DEFAULT_NOISE_LEVELS,
    seed: int = 42,
    ranker: BaseRanker | None = None,
) -> TrustLabReport:
    """Run alarm-offset, modality-dropout, and seeded noise stress tests on a case."""
    r = ranker or get_ranker(method, seed=seed)
    base_res: RankingResult = r.rank(case, base_onset_s)
    base_order = base_res.ranked_services
    base_top1 = base_order[0] if base_order else ""

    def _rank_of(order: list[str], svc: str) -> int:
        try:
            return order.index(svc) + 1
        except ValueError:
            return len(order) + 1

    # 1. Alarm offset sweep (-120 s to +120 s)
    offset_probes: list[OffsetProbe] = []
    min_t = case.time_start_s + 20.0
    max_t = case.time_end_s - 20.0
    for off in offsets_s:
        eff_t = float(np.clip(base_onset_s + off, min_t, max_t))
        res = r.rank(case, eff_t)
        order = res.ranked_services
        offset_probes.append(
            OffsetProbe(
                offset_s=off,
                effective_onset_s=eff_t,
                top1_service=order[0] if order else "",
                top3_services=order[:3],
                baseline_top1_rank=_rank_of(order, base_top1),
                rank_correlation=round(_spearman_rank_corr(base_order, order), 4),
            )
        )

    # 2. Modality dropout sweep
    modality_configs = [
        ("all_available", True, True, True),
        ("drop_logs", True, False, True),
        ("drop_traces", True, True, False),
        ("metrics_only", True, False, False),
        ("drop_metrics", False, True, True),
    ]
    mod_probes: list[ModalityProbe] = []
    for cfg_name, km, kl, kt in modality_configs:
        sub_case = _clone_case_with_sources(case, keep_metrics=km, keep_logs=kl, keep_traces=kt)
        res = r.rank(sub_case, base_onset_s)
        order = res.ranked_services
        used = []
        if km:
            used.append("metrics")
        if kl and sub_case.has_logs:
            used.append("logs")
        if kt and sub_case.has_traces:
            used.append("traces")
        mod_probes.append(
            ModalityProbe(
                config=cfg_name,
                sources=used,
                top1_service=order[0] if order else "",
                top3_services=order[:3],
                baseline_top1_rank=_rank_of(order, base_top1),
            )
        )

    # 3. Seeded noise sweep
    noise_probes: list[NoiseProbe] = []
    for sigma in noise_levels:
        noisy = _clone_case_with_sources(case, noise_sigma=sigma, seed=seed)
        res = r.rank(noisy, base_onset_s)
        order = res.ranked_services
        noise_probes.append(
            NoiseProbe(
                noise_sigma=sigma,
                seed=seed,
                top1_service=order[0] if order else "",
                top3_services=order[:3],
                baseline_top1_rank=_rank_of(order, base_top1),
            )
        )

    return TrustLabReport(
        opaque_id=case.opaque_id,
        method=r.name,
        base_onset_s=base_onset_s,
        baseline_top1=base_top1,
        offset_sweep=offset_probes,
        modality_ablation=mod_probes,
        noise_sweep=noise_probes,
    )
