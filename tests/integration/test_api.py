"""API integration tests covering all endpoints, input validation, and hidden ground truth."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from tests.fixtures.synthetic import make_synthetic_case

from faultline.api.app import create_app


def _make_client(tmp_path: Path) -> tuple[TestClient, str]:
    app = create_app(data_dir=tmp_path / "empty_data", results_dir=tmp_path / "empty_res")
    case, truth = make_synthetic_case(opaque_id="fl_synth_api01", culprit="payments", seed=55)
    app.state.registry.register_synthetic(
        case,
        {
            "root_cause_service": truth.root_cause_service,
            "mapped_root_cause_service": truth.mapped_root_cause_service,
            "fault": truth.fault,
            "fault_description": truth.fault_description,
            "inject_time_s": truth.inject_time_s,
            "inject_offset_s": round(truth.inject_time_s - case.time_start_s, 1),
        },
    )
    return TestClient(app), case.opaque_id


def test_api_health_cases_timeline_graph_rank_report(tmp_path: Path) -> None:
    client, cid = _make_client(tmp_path)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["cases_available"] == 1

    r = client.get("/api/cases")
    assert r.status_code == 200
    assert r.json()["cases"][0]["opaque_id"] == cid

    # Ground truth MUST stay hidden by default
    tl = client.get(f"/api/cases/{cid}/timeline")
    assert tl.status_code == 200
    assert "ground_truth" not in tl.json()

    # Ground truth appears only when reveal=true
    tl_rev = client.get(f"/api/cases/{cid}/timeline?reveal=true")
    assert tl_rev.status_code == 200
    assert tl_rev.json()["ground_truth"]["root_cause_service"] == "payments"

    gr = client.get(f"/api/cases/{cid}/graph")
    assert gr.status_code == 200
    assert gr.json()["has_traces"] is True
    assert len(gr.json()["edges"]) >= 1

    rk = client.post(
        f"/api/cases/{cid}/rank",
        json={"method": "ensemble_marginalised", "onset_mode": "estimated", "offset_s": 0, "run_trust": True},
    )
    assert rk.status_code == 200
    body = rk.json()
    assert body["ranking"][0]["service"] == "payments"
    assert len(body["evidence"]) == 5
    assert len(body["trust"]["offset_sweep"]) == 7

    md = client.get(f"/api/cases/{cid}/report.md")
    assert md.status_code == 200
    assert "# Incident Analysis Report" in md.text


def test_api_rejects_path_traversal_and_invalid_ids(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    assert client.get("/api/cases/..%2Fetc%2Fpasswd/timeline").status_code in (400, 404)
    assert client.get("/api/cases/unknown_case_id/timeline").status_code == 404
    assert client.get("/api/cases/BAD-ID!/timeline").status_code == 400


def test_api_lab_fault_lifecycle(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    r = client.post(
        "/api/lab/faults",
        json={"service": "payments", "fault_type": "latency", "intensity": 2.0, "duration_s": 30},
    )
    assert r.status_code == 200
    assert r.json()["fault"]["service"] == "payments"

    inc = client.get("/api/lab/incidents")
    assert inc.status_code == 200
    assert len(inc.json()["active_faults"]) == 1

    d = client.delete("/api/lab/faults")
    assert d.status_code == 200
    assert d.json()["cleared_count"] == 1
