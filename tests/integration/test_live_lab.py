"""Live chaos lab integration test: inject a fault, verify telemetry changes, report ranker result."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
from lab.collector.telemetry import TelemetryCollector
from lab.faults.controller import FaultRegistry
from lab.services.factory import build_service_app

from faultline.onset import estimate_onset
from faultline.rankers import OnsetMarginalisedEnsemble


def test_live_lab_fault_changes_telemetry_and_reports_ranker() -> None:
    """Inject a latency fault into payments, confirm telemetry shifts, report (do not assert) ranker outcome."""
    faults = FaultRegistry()
    collector = TelemetryCollector()

    # Build in-process service chain (toy environment)
    storage_client = TestClient(build_service_app("storage", faults, collector))
    payments_client = TestClient(build_service_app("payments", faults, collector))
    inventory_client = TestClient(build_service_app("inventory", faults, collector))
    orders_client = TestClient(build_service_app("orders", faults, collector))
    gateway_client = TestClient(build_service_app("gateway", faults, collector))

    def _run_tick(n_req: int = 3) -> None:
        for _ in range(n_req):
            tid = f"tr_{time.time_ns()}"
            r1 = gateway_client.get("/work", headers={"X-Trace-Id": tid})
            sid1 = r1.json()["span_id"]
            r2 = orders_client.get("/work", headers={"X-Trace-Id": tid, "X-Parent-Span-Id": sid1})
            sid2 = r2.json()["span_id"]
            payments_client.get("/work", headers={"X-Trace-Id": tid, "X-Parent-Span-Id": sid2})
            inventory_client.get("/work", headers={"X-Trace-Id": tid, "X-Parent-Span-Id": sid2})
            storage_client.get("/work", headers={"X-Trace-Id": tid, "X-Parent-Span-Id": sid2})
        collector.flush_second()

    # Baseline ticks
    for _ in range(12):
        _run_tick(2)

    pre_lat = [r["payments_latency-90"] for r in collector.metrics_rows]

    # Inject bounded auto-expiring latency fault into payments
    faults.inject("payments", "latency", intensity=3.0, duration_s=30.0)
    for _ in range(8):
        _run_tick(2)

    post_lat = [r["payments_latency-90"] for r in list(collector.metrics_rows)[12:]]

    # Assert telemetry genuinely changed
    assert sum(post_lat) / len(post_lat) > (sum(pre_lat) / len(pre_lat)) * 3.0

    # Stop all faults and confirm cleared
    assert faults.stop_all() == 1
    assert faults.list_active() == []

    # Run FaultLine onset + ranker and REPORT (do not assert) whether it ranked payments #1
    case = collector.to_incident_case("fl_lab_test01")
    onset = estimate_onset(case)
    res = OnsetMarginalisedEnsemble().rank(case, onset)
    top3 = res.ranked_services[:3]
    print(f"[Toy Live Lab Report] Injected: payments (latency) | Ranker top-3: {top3}")
    assert len(res.scores) == 5
