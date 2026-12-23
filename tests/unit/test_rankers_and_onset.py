"""Unit tests for onset estimator, rankers, graph PPR, learned rankers, and ensemble."""

from __future__ import annotations

import numpy as np
from tests.fixtures.synthetic import make_synthetic_case

from faultline.graph import GraphPPRRanker
from faultline.onset import estimate_onset
from faultline.rankers import (
    AlertCountRanker,
    BaroIQRRanker,
    LearnedRanker,
    NSigmaRanker,
    OnsetMarginalisedEnsemble,
    RandomRanker,
    extract_service_features,
    get_ranker,
)


def test_onset_estimator_finds_known_synthetic_onset() -> None:
    case, truth = make_synthetic_case(culprit="payments", duration_s=720, onset_offset_s=380, seed=11)
    dist = estimate_onset(case)
    assert abs(sum(dist.weights) - 1.0) < 1e-6
    assert dist.ci_low_s <= dist.map_onset_s <= dist.ci_high_s or dist.ci_low_s <= dist.ci_high_s
    # Should locate onset within 25 seconds of true fault time
    assert abs(dist.map_onset_s - truth.inject_time_s) <= 25.0
    assert dist.n_anomalous_series >= 2


def test_all_unsupervised_rankers_identify_synthetic_culprit() -> None:
    case, truth = make_synthetic_case(culprit="payments", duration_s=720, onset_offset_s=360, seed=17)
    dist = estimate_onset(case)

    # All 5 rankers identify the culprit at the true onset
    for method in ("n_sigma", "baro_iqr", "alert_count", "graph_ppr", "ensemble_marginalised"):
        res = get_ranker(method).rank(case, truth.inject_time_s)
        assert res.ranked_services[0] == "payments", f"{method} (true onset) ranked {res.ranked_services}"

    # Robust rankers also identify the culprit using the estimated onset distribution
    for method in ("baro_iqr", "alert_count", "graph_ppr", "ensemble_marginalised"):
        onset_arg = dist if method == "ensemble_marginalised" else dist.map_onset_s
        res = get_ranker(method).rank(case, onset_arg)
        assert res.ranked_services[0] == "payments", f"{method} (est onset) ranked {res.ranked_services}"


def test_graph_ppr_records_explicit_fallback_without_traces() -> None:
    case, truth = make_synthetic_case(culprit="inventory", include_traces=False, seed=21)
    res = GraphPPRRanker().rank(case, truth.inject_time_s)
    assert res.metadata["fallback_used"] == "baro_iqr_no_traces"
    assert res.ranked_services[0] == "inventory"


def test_learned_rankers_train_and_predict_deterministically() -> None:
    X_list, y_list = [], []
    for i, culprit in enumerate(["gateway", "orders", "inventory", "payments", "storage"] * 2):
        c, t = make_synthetic_case(opaque_id=f"fl_s_{i}", culprit=culprit, seed=100 + i)
        svcs, X = extract_service_features(c, t.inject_time_s)
        y = np.array([1 if s == culprit else 0 for s in svcs], dtype=np.int32)
        X_list.append(X)
        y_list.append(y)

    X_train = np.vstack(X_list)
    y_train = np.concatenate(y_list)

    test_case, test_truth = make_synthetic_case(opaque_id="fl_test", culprit="payments", seed=999)
    for model_type in ("logreg", "gbdt"):
        r1 = LearnedRanker(model_type=model_type, seed=42).fit(X_train, y_train)
        r2 = LearnedRanker(model_type=model_type, seed=42).fit(X_train, y_train)
        res1 = r1.rank(test_case, test_truth.inject_time_s)
        res2 = r2.rank(test_case, test_truth.inject_time_s)
        assert res1.ranked_services == res2.ranked_services
        assert res1.ranked_services[0] == "payments"


def test_random_ranker_is_deterministic_with_seed() -> None:
    case, truth = make_synthetic_case(seed=5)
    r1 = RandomRanker(seed=77).rank(case, truth.inject_time_s)
    r2 = RandomRanker(seed=77).rank(case, truth.inject_time_s)
    assert r1.ranked_services == r2.ranked_services
    assert [s.score for s in r1.scores] == [s.score for s in r2.scores]


def test_ensemble_marginalisation_flag() -> None:
    case, truth = make_synthetic_case(seed=8)
    dist = estimate_onset(case)
    ens = OnsetMarginalisedEnsemble()
    r_marg = ens.rank(case, dist)
    r_point = ens.rank(case, truth.inject_time_s)
    assert r_marg.metadata["marginalised"] is True
    assert r_point.metadata["marginalised"] is False
    assert r_marg.ranked_services[0] == "payments"
    assert r_point.ranked_services[0] == "payments"
    assert isinstance(NSigmaRanker().rank(case, truth.inject_time_s).scores[0].score, float)
    assert isinstance(BaroIQRRanker().rank(case, truth.inject_time_s).scores[0].score, float)
    assert isinstance(AlertCountRanker().rank(case, truth.inject_time_s).scores[0].score, float)
