"""Five lightweight FastAPI microservices (gateway, orders, inventory, payments, storage) for toy lab."""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException

from lab.collector.telemetry import TelemetryCollector
from lab.faults.controller import FaultRegistry


def _apply_fault(
    service: str,
    faults: FaultRegistry,
    rng_seed: int = 0,
) -> tuple[float, int, float, float]:
    """Execute bounded fault effects (latency, error_rate, cpu, memory).

    Returns (extra_latency_ms, status_code, cpu_bump, mem_bump).
    """
    active = faults.get(service)
    if active is None:
        return 0.0, 0, 0.0, 0.0

    if active.fault_type == "latency":
        delay_s = min(0.05 * active.intensity, 0.4)
        time.sleep(delay_s)
        return delay_s * 1000.0, 0, 2.0, 0.0

    if active.fault_type == "error_rate":
        # Deterministic error rate proportional to intensity (up to 100%)
        prob = min(0.25 * active.intensity, 1.0)
        h = int(hashlib.sha256(f"{service}:{rng_seed}:{time.time_ns()}".encode()).hexdigest()[:6], 16)
        if (h / 0xFFFFFF) < prob:
            return 5.0, 500, 3.0, 0.0
        return 0.0, 0, 0.0, 0.0

    if active.fault_type == "cpu":
        # Bounded CPU burn (~5-25 ms)
        iters = int(min(25_000 * active.intensity, 120_000))
        acc = 0
        for i in range(iters):
            acc = (acc + i * i) % 9973
        _ = acc
        return 10.0 * active.intensity, 0, 35.0 * active.intensity, 0.0

    if active.fault_type == "memory":
        # Bounded temporary allocation (1-10 MB) released immediately after request
        n_bytes = int(min(1_000_000 * active.intensity, 10_000_000))
        buf = bytearray(n_bytes)
        buf[0] = 1
        del buf
        return 8.0 * active.intensity, 0, 5.0, 40.0 * active.intensity

    return 0.0, 0, 0.0, 0.0


def build_service_app(
    service_name: str,
    faults: FaultRegistry,
    collector: TelemetryCollector,
    downstream_urls: dict[str, str] | None = None,
) -> FastAPI:
    """Create a FastAPI app for one of the 5 toy microservices with trace propagation."""
    app = FastAPI(title=f"FaultLine Toy Lab - {service_name}")
    ds = downstream_urls or {}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"service": service_name, "status": "ok", "environment": "toy_local_chaos_lab"}

    @app.get("/work")
    def work(
        x_trace_id: str | None = Header(default=None),
        x_parent_span_id: str | None = Header(default=None),
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace_id = x_trace_id or uuid.uuid4().hex[:16]
        span_id = uuid.uuid4().hex[:12]
        parent_id = x_parent_span_id or ""

        _, status_code, cpu_b, mem_b = _apply_fault(service_name, faults)

        downstream_results: dict[str, Any] = {}
        headers = {"X-Trace-Id": trace_id, "X-Parent-Span-Id": span_id}
        for target_name, url in ds.items():
            try:
                with httpx.Client(timeout=2.0) as client:
                    resp = client.get(f"{url}/work", headers=headers)
                    downstream_results[target_name] = resp.status_code
                    if resp.status_code >= 500 and status_code == 0:
                        status_code = 502
            except Exception:
                downstream_results[target_name] = 504
                if status_code == 0:
                    status_code = 504

        dur_ms = (time.perf_counter() - t0) * 1000.0 + 3.0
        collector.record_span(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_id,
            service=service_name,
            operation=f"GET /{service_name}/work",
            duration_ms=dur_ms,
            status_code=status_code,
            cpu_bump=cpu_b,
            mem_bump=mem_b,
        )
        if status_code >= 500:
            raise HTTPException(status_code=status_code, detail=f"{service_name} fault injected")
        return {
            "service": service_name,
            "trace_id": trace_id,
            "span_id": span_id,
            "duration_ms": round(dur_ms, 2),
            "downstream": downstream_results,
        }

    return app
