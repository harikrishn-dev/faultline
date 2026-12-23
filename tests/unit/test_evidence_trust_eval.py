"""Unit tests for evidence builder, trust lab, evaluation harness, and Markdown report."""

from __future__ import annotations

from tests.fixtures.synthetic import make_synthetic_case

from faultline.evaluation import (
    CaseEvalRow,
    cluster_bootstrap_ci,
    paired_cluster_bootstrap,
    score_ranking,
    summarize_rows,
)
from faultline.evidence import build_evidence, mask_log_template
from faultline.onset import estimate_onset
from faultline.rankers import OnsetMarginalisedEnsemble
from faultline.report import render_incident_markdown
from faultline.trust import run_trust_lab


def test_evidence_and_markdown_report() -> None:
    case, _ = make_synthetic_case(culprit="payments", seed=33)
    dist = estimate_onset(case)
    ranking = OnsetMarginalisedEnsemble().rank(case, dist)
    evidences = build_evidence(case, ranking, top_k=3)

    assert len(evidences) == 3
    assert evidences[0].service == "payments"
    assert len(evidences[0].changed_metrics) >= 1
    assert len(evidences[0].new_log_templates) >= 1
    assert len(evidences[0].degraded_trace_edges) >= 1
    assert "payments" in evidences[0].summary

    trust = run_trust_lab(case, dist.map_onset_s, method="ensemble_marginalised")
    assert len(trust.offset_sweep) == 7
    assert len(trust.modality_ablation) == 5
    assert len(trust.noise_sweep) == 4

    md = render_incident_markdown(case, dist, ranking, evidences, trust)
    assert "# Incident Analysis Report" in md
    assert "payments" in md
    assert "Trust Stress-Test Summary" in md
    assert "Limits & Interpretation Notes" in md


def test_mask_log_template() -> None:
    t = mask_log_template("ERROR timeout 10.0.0.5 req 12345 uuid 550e8400-e29b-41d4-a716-446655440000")
    assert "<IP>" in t and "<NUM>" in t and "<UUID>" in t


def test_evaluation_db_mapping_and_bootstrap() -> None:
    _, truth = make_synthetic_case(culprit="orders", seed=9)
    # Ranking puts orders-db first -> maps to orders -> AC@1 == 1.0
    rank, ac1, ac3, ac5, avg5 = score_ranking(["orders-db", "gateway", "payments"], truth)
    assert rank == 1
    assert ac1 == 1.0 and ac3 == 1.0 and ac5 == 1.0 and avg5 == 1.0

    rows_a = [
        CaseEvalRow(f"c{i}", "RE1", "ob", f"f{i%3}", f"s{i%4}", "mA", "est", 0, "s0", ["s0"], 1 if i % 2 == 0 else 2, 1.0 if i % 2 == 0 else 0.0, 1.0, 1.0, 1.0 if i % 2 == 0 else 0.8, 5.0, 12.0)
        for i in range(12)
    ]
    rows_b = [
        CaseEvalRow(f"c{i}", "RE1", "ob", f"f{i%3}", f"s{i%4}", "mB", "est", 0, "s1", ["s1"], 3, 0.0, 1.0, 1.0, 0.6, 20.0, 10.0)
        for i in range(12)
    ]
    ci = cluster_bootstrap_ci(rows_a, "ac1", n_boot=200, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    paired = paired_cluster_bootstrap(rows_a, rows_b, "ac1", n_boot=200, seed=42)
    assert paired["delta"] > 0.0
    summ = summarize_rows(rows_a, n_boot=200, seed=42)
    assert summ["n_cases"] == 12
    assert "onset_error_s" in summ
