"""Robust CUSUM fault-onset estimator with 10-second discrete uncertainty distribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from faultline.ingest.schema import IncidentCase

MAD_SCALE = 1.4826


@dataclass
class OnsetDistribution:
    """Discrete probability distribution over candidate fault onset times (10 s bins)."""

    bin_times_s: list[float]
    weights: list[float]
    map_onset_s: float
    expected_onset_s: float
    ci_low_s: float
    ci_high_s: float
    n_anomalous_series: int

    def top_k_bins(self, k: int = 7) -> list[tuple[float, float]]:
        """Return top-k (time_s, renormalized_weight) pairs for fast onset marginalisation."""
        pairs = sorted(zip(self.bin_times_s, self.weights, strict=True), key=lambda x: x[1], reverse=True)[:k]
        total = sum(w for _, w in pairs)
        if total <= 0:
            return [(self.map_onset_s, 1.0)]
        return [(t, w / total) for t, w in pairs]


def _robust_scale(arr: np.ndarray) -> tuple[float, float]:
    """Return (median, robust_sigma) from a reference array."""
    finite = arr[np.isfinite(arr)]
    if len(finite) < 3:
        return 0.0, 0.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) * MAD_SCALE
    if mad > 1e-9:
        return med, mad
    q75, q25 = np.percentile(finite, [75, 25])
    iqr_scale = float(q75 - q25) / 1.349
    if iqr_scale > 1e-9:
        return med, iqr_scale
    std = float(np.std(finite))
    return med, std


def estimate_onset(
    case: IncidentCase,
    ref_window_s: float = 120.0,
    bin_size_s: float = 10.0,
    cusum_k: float = 1.0,
    cusum_h: float = 15.0,
    temperature: float = 0.5,
) -> OnsetDistribution:
    """Estimate fault onset time distribution from metrics without any ground-truth labels.

    Uses per-series two-sided robust CUSUM calibrated on the initial reference segment
    [time_start, time_start + ref_window_s] and aggregates crossing evidence into 10 s bins.
    """
    times = case.metrics["time"].to_numpy(dtype=np.float64)
    if len(times) < 10:
        mid = float(times[len(times) // 2]) if len(times) else case.time_start_s
        return OnsetDistribution(
            bin_times_s=[mid],
            weights=[1.0],
            map_onset_s=mid,
            expected_onset_s=mid,
            ci_low_s=mid,
            ci_high_s=mid,
            n_anomalous_series=0,
        )

    duration = float(times[-1] - times[0])
    eff_ref = min(ref_window_s, max(20.0, duration * 0.25))
    ref_end_t = times[0] + eff_ref
    search_end_t = max(ref_end_t + bin_size_s, times[-1] - 30.0)

    bin_edges = np.arange(ref_end_t, search_end_t + bin_size_s, bin_size_s)
    if len(bin_edges) < 2:
        bin_edges = np.array([ref_end_t, ref_end_t + bin_size_s])
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    n_bins = len(bin_centers)
    bin_scores = np.zeros(n_bins, dtype=np.float64)

    ref_mask = times <= ref_end_t
    search_idx = np.where((times > ref_end_t) & (times <= search_end_t))[0]
    if len(search_idx) == 0:
        search_idx = np.arange(max(1, len(times) // 4), len(times))

    metric_cols = [c for c in case.metrics.columns if c != "time"]
    n_anomalous = 0

    for col in metric_cols:
        vals = case.metrics[col].to_numpy(dtype=np.float64)
        ref_vals = vals[ref_mask]
        med, scale = _robust_scale(ref_vals)
        if scale < 1e-9:
            continue

        # Standardized residuals over the search segment
        seg = vals[search_idx]
        z = np.where(np.isfinite(seg), (seg - med) / scale, 0.0)
        z = np.clip(z, -20.0, 20.0)

        # Exact vectorized two-sided CUSUM via Lindley's recursion:
        # S_t = max(0, S_{t-1} + x_t) == C_t - min_{0<=j<=t} C_j with C_0 = 0
        cp = np.cumsum(z - cusum_k)
        sp = cp - np.minimum(0.0, np.minimum.accumulate(cp))
        cm = np.cumsum(-z - cusum_k)
        sm = cm - np.minimum(0.0, np.minimum.accumulate(cm))

        cusum = np.maximum(sp, sm)
        peak = float(np.max(cusum)) if len(cusum) else 0.0
        if peak < cusum_h:
            continue

        n_anomalous += 1
        # Backtrack from first threshold crossing to where CUSUM began rising from 0
        cross_positions = np.where(cusum >= cusum_h)[0]
        first_cross = int(cross_positions[0])
        onset_pos = first_cross
        while onset_pos > 0 and cusum[onset_pos - 1] > 0.0:
            onset_pos -= 1

        t_est = float(times[search_idx[onset_pos]])
        series_weight = float(min(peak, 500.0))

        # Distribute vote smoothly with a narrow 10 s kernel around estimated change-point
        dists = (bin_centers - t_est) / bin_size_s
        bin_scores += series_weight * np.exp(-0.5 * (dists**2))

    if float(np.max(bin_scores)) <= 0.0:
        weights = np.full(n_bins, 1.0 / n_bins, dtype=np.float64)
    else:
        scaled = (bin_scores - np.max(bin_scores)) / max(1e-6, temperature * float(np.std(bin_scores) + 1e-6))
        exps = np.exp(np.clip(scaled, -50.0, 0.0))
        weights = exps / float(np.sum(exps))

    map_idx = int(np.argmax(weights))
    map_onset = float(bin_centers[map_idx])
    expected_onset = float(np.sum(bin_centers * weights))

    cdf = np.cumsum(weights)
    ci_low_idx = int(np.searchsorted(cdf, 0.10))
    ci_high_idx = int(np.searchsorted(cdf, 0.90))
    ci_low = float(bin_centers[min(ci_low_idx, n_bins - 1)])
    ci_high = float(bin_centers[min(ci_high_idx, n_bins - 1)])

    return OnsetDistribution(
        bin_times_s=[float(x) for x in bin_centers],
        weights=[float(w) for w in weights],
        map_onset_s=map_onset,
        expected_onset_s=expected_onset,
        ci_low_s=ci_low,
        ci_high_s=ci_high,
        n_anomalous_series=n_anomalous,
    )
