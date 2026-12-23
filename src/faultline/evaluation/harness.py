"""Evaluation harness: scoring, -db mapping, cluster bootstrap CIs, and paired comparisons.

ONLY this module may read GroundTruthRecord labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from faultline.ingest.loader import map_db_service
from faultline.ingest.schema import GroundTruthRecord


@dataclass
class CaseEvalRow:
    opaque_id: str
    suite: str
    system: str
    fault: str
    mapped_root_cause: str
    method: str
    onset_mode: str
    offset_s: int
    top1_service: str
    top5_services: list[str]
    true_rank: int | None
    ac1: float
    ac3: float
    ac5: float
    avg5: float
    onset_error_s: float | None
    runtime_ms: float

    @property
    def cluster_key(self) -> tuple[str, str, str]:
        return (self.system, self.mapped_root_cause, self.fault)


def score_ranking(ranked_services: list[str], truth: GroundTruthRecord) -> tuple[int | None, float, float, float, float]:
    """Score a ranked service list against GroundTruthRecord with RCAEval -db owner mapping.

    Returns (true_rank_1based_or_None, ac1, ac3, ac5, avg5).
    """
    target = truth.mapped_root_cause_service
    seen: set[str] = set()
    mapped_order: list[str] = []
    for svc in ranked_services:
        m = map_db_service(svc)
        if m not in seen:
            seen.add(m)
            mapped_order.append(m)

    try:
        rank = mapped_order.index(target) + 1
    except ValueError:
        rank = None

    def _ac(k: int) -> float:
        return 1.0 if (rank is not None and rank <= k) else 0.0

    ac1 = _ac(1)
    ac2 = _ac(2)
    ac3 = _ac(3)
    ac4 = _ac(4)
    ac5 = _ac(5)
    avg5 = (ac1 + ac2 + ac3 + ac4 + ac5) / 5.0
    return rank, ac1, ac3, ac5, avg5


def cluster_bootstrap_ci(
    rows: list[CaseEvalRow],
    metric_attr: str = "ac1",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute point estimate and 95% cluster bootstrap CI with cluster=(system, service, fault)."""
    if not rows:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_cases": 0, "n_clusters": 0}

    by_cluster: dict[tuple[str, str, str], list[float]] = {}
    all_vals: list[float] = []
    for r in rows:
        v = float(getattr(r, metric_attr))
        all_vals.append(v)
        by_cluster.setdefault(r.cluster_key, []).append(v)

    point = float(np.mean(all_vals))
    cluster_keys = sorted(by_cluster.keys())
    n_c = len(cluster_keys)
    if n_c < 2:
        return {
            "mean": round(point, 4),
            "ci_low": round(point, 4),
            "ci_high": round(point, 4),
            "n_cases": len(rows),
            "n_clusters": n_c,
        }

    cluster_sums = np.array([sum(by_cluster[k]) for k in cluster_keys], dtype=np.float64)
    cluster_lens = np.array([len(by_cluster[k]) for k in cluster_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = cluster_sums[idx].sum(axis=1) / cluster_lens[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])

    return {
        "mean": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_cases": len(rows),
        "n_clusters": n_c,
    }


def paired_cluster_bootstrap(
    rows_a: list[CaseEvalRow],
    rows_b: list[CaseEvalRow],
    metric_attr: str = "ac1",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired cluster bootstrap comparing method A minus baseline B on matching opaque_ids."""
    map_a = {r.opaque_id: r for r in rows_a}
    map_b = {r.opaque_id: r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n_paired": 0}

    by_cluster: dict[tuple[str, str, str], list[float]] = {}
    diffs: list[float] = []
    for cid in common:
        ra, rb = map_a[cid], map_b[cid]
        d = float(getattr(ra, metric_attr)) - float(getattr(rb, metric_attr))
        diffs.append(d)
        by_cluster.setdefault(ra.cluster_key, []).append(d)

    delta = float(np.mean(diffs))
    cluster_keys = sorted(by_cluster.keys())
    n_c = len(cluster_keys)
    if n_c < 2:
        return {
            "delta": round(delta, 4),
            "ci_low": round(delta, 4),
            "ci_high": round(delta, 4),
            "p_value": 1.0,
            "n_paired": len(common),
        }

    c_sums = np.array([sum(by_cluster[k]) for k in cluster_keys], dtype=np.float64)
    c_lens = np.array([len(by_cluster[k]) for k in cluster_keys], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_deltas = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: delta == 0
    p_pos = float(np.mean(boot_deltas <= 0.0))
    p_neg = float(np.mean(boot_deltas >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "delta": round(delta, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_value": round(p_val, 4),
        "n_paired": len(common),
    }


def summarize_rows(rows: list[CaseEvalRow], n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """Compute pooled metrics + cluster bootstrap CIs + onset error + runtime stats."""
    if not rows:
        return {"n_cases": 0}

    runtimes = np.array([r.runtime_ms for r in rows], dtype=np.float64)
    onset_errs = np.array([r.onset_error_s for r in rows if r.onset_error_s is not None], dtype=np.float64)

    summary: dict[str, Any] = {
        "n_cases": len(rows),
        "ac1": cluster_bootstrap_ci(rows, "ac1", n_boot=n_boot, seed=seed),
        "ac3": cluster_bootstrap_ci(rows, "ac3", n_boot=n_boot, seed=seed),
        "avg5": cluster_bootstrap_ci(rows, "avg5", n_boot=n_boot, seed=seed),
        "runtime_ms_median": round(float(np.median(runtimes)), 2),
        "runtime_ms_p95": round(float(np.percentile(runtimes, 95)), 2),
    }
    if len(onset_errs) > 0:
        abs_errs = np.abs(onset_errs)
        summary["onset_error_s"] = {
            "mae": round(float(np.mean(abs_errs)), 2),
            "median_abs": round(float(np.median(abs_errs)), 2),
            "bias_mean": round(float(np.mean(onset_errs)), 2),
            "p90_abs": round(float(np.percentile(abs_errs, 90)), 2),
        }
    return summary
