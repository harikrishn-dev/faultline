"""Property-based tests verifying permutation invariance, renaming invariance, and robustness."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.fixtures.synthetic import make_synthetic_case

from faultline.ingest.schema import IncidentCase
from faultline.onset import estimate_onset
from faultline.rankers import get_ranker


def _permute_and_rename_case(case: IncidentCase, rename_map: dict[str, str], col_perm: list[str]) -> IncidentCase:
    new_metrics = case.metrics[["time"] + col_perm].copy()
    renamed_cols = {}
    new_metric_map: dict[str, list[str]] = {}
    for c in col_perm:
        svc, metric = c.split("_", 1)
        new_svc = rename_map[svc]
        new_c = f"{new_svc}_{metric}"
        renamed_cols[c] = new_c
        new_metric_map.setdefault(new_svc, []).append(new_c)
    new_metrics = new_metrics.rename(columns=renamed_cols)

    new_logs = case.logs.copy() if case.logs is not None else None
    if new_logs is not None:
        new_logs["service"] = new_logs["service"].map(lambda s: rename_map.get(s, s))

    new_traces = case.traces.copy() if case.traces is not None else None
    if new_traces is not None:
        new_traces["service"] = new_traces["service"].map(lambda s: rename_map.get(s, s))

    return IncidentCase(
        opaque_id=case.opaque_id,
        suite=case.suite,
        system=case.system,
        services=sorted(rename_map.values()),
        time_start_s=case.time_start_s,
        time_end_s=case.time_end_s,
        metrics=new_metrics,
        metric_map=new_metric_map,
        logs=new_logs,
        traces=new_traces,
    )


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(min_value=1, max_value=500))
def test_service_order_and_renaming_do_not_change_scores(seed: int) -> None:
    case, truth = make_synthetic_case(culprit="payments", duration_s=360, onset_offset_s=180, seed=seed)
    rng = np.random.default_rng(seed)

    # Permute column order and rename services to arbitrary tokens
    metric_cols = [c for c in case.metrics.columns if c != "time"]
    perm_cols = list(rng.permutation(metric_cols))
    rename_map = {svc: f"svc-{idx:02d}" for idx, svc in enumerate(rng.permutation(case.services))}
    transformed = _permute_and_rename_case(case, rename_map, perm_cols)

    for method in ("n_sigma", "baro_iqr", "alert_count", "graph_ppr", "ensemble_marginalised"):
        ranker = get_ranker(method)
        r_orig = ranker.rank(case, truth.inject_time_s)
        r_trans = ranker.rank(transformed, truth.inject_time_s)

        orig_scores = {rename_map[s.service]: s.score for s in r_orig.scores}
        trans_scores = {s.service: s.score for s in r_trans.scores}

        for new_svc, sc in orig_scores.items():
            assert math.isclose(sc, trans_scores[new_svc], rel_tol=1e-5, abs_tol=1e-5), (
                f"{method}: score changed after rename/permute for {new_svc}: {sc} vs {trans_scores[new_svc]}"
            )


@settings(max_examples=10, deadline=None)
@given(
    nan_frac=st.floats(min_value=0.0, max_value=0.5),
    drop_logs=st.booleans(),
    drop_traces=st.booleans(),
    make_constant=st.booleans(),
)
def test_nans_constant_series_and_missing_sources_never_crash(
    nan_frac: float, drop_logs: bool, drop_traces: bool, make_constant: bool
) -> None:
    case, truth = make_synthetic_case(
        duration_s=300,
        onset_offset_s=150,
        include_logs=not drop_logs,
        include_traces=not drop_traces,
        seed=42,
    )
    rng = np.random.default_rng(7)
    df = case.metrics.copy()
    for col in df.columns:
        if col == "time":
            continue
        arr = df[col].to_numpy(dtype=np.float64).copy()
        if make_constant:
            arr[:] = 1.0
        if nan_frac > 0:
            mask = rng.random(len(arr)) < nan_frac
            arr[mask] = np.nan
        df[col] = arr
    case.metrics = df

    dist = estimate_onset(case)
    assert math.isclose(sum(dist.weights), 1.0, rel_tol=1e-5, abs_tol=1e-5)

    for method in ("random", "n_sigma", "baro_iqr", "alert_count", "graph_ppr", "ensemble_marginalised"):
        res = get_ranker(method).rank(case, dist)
        assert len(res.scores) == len(case.services)
        assert all(math.isfinite(s.score) for s in res.scores)
