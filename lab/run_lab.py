#!/usr/bin/env python3
"""Single-script launcher for FaultLine's 5-service toy live chaos lab (no Docker required).

Starts:
  - storage   (127.0.0.1:8105)
  - payments  (127.0.0.1:8104) -> calls storage
  - inventory (127.0.0.1:8103) -> calls storage
  - orders    (127.0.0.1:8102) -> calls payments, inventory
  - gateway   (127.0.0.1:8101) -> calls orders
  - controller(127.0.0.1:8100) -> fault injection, stop-all, and live telemetry snapshot
"""

from __future__ import annotations

import threading
import time
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

from lab.collector.telemetry import TelemetryCollector
from lab.faults.controller import FaultRegistry
from lab.services.factory import build_service_app

SERVICE_PORTS = {
    "gateway": 8101,
    "orders": 8102,
    "inventory": 8103,
    "payments": 8104,
    "storage": 8105,
}


class FaultSpec(BaseModel):
    service: Literal["gateway", "orders", "inventory", "payments", "storage"]
    fault_type: Literal["latency", "error_rate", "cpu", "memory"]
    intensity: float = Field(default=2.0, gt=0.0, le=10.0)
    duration_s: int = Field(default=30, ge=5, le=120)


def create_controller_app(faults: FaultRegistry, collector: TelemetryCollector) -> FastAPI:
    app = FastAPI(title="FaultLine Toy Chaos Lab Controller")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "environment": "toy_local_chaos_lab",
            "services": list(SERVICE_PORTS.keys()),
            "timesteps_collected": len(collector.metrics_rows),
        }

    @app.post("/faults")
    def inject(spec: FaultSpec) -> dict[str, Any]:
        active = faults.inject(spec.service, spec.fault_type, spec.intensity, spec.duration_s)
        return {"status": "injected", "fault": active.__dict__, "environment": "toy_local_chaos_lab"}

    @app.delete("/faults")
    def stop_all() -> dict[str, Any]:
        n = faults.stop_all()
        return {"status": "stopped_all", "cleared": n}

    @app.get("/faults")
    def list_faults() -> dict[str, Any]:
        return {
            "environment": "toy_local_chaos_lab",
            "active_faults": [f.__dict__ for f in faults.list_active()],
        }

    return app


def _serve_in_thread(app: FastAPI, port: int) -> threading.Thread:
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return t


def start_lab(load_interval_s: float = 0.5) -> tuple[FaultRegistry, TelemetryCollector, threading.Event]:
    """Start all 5 services, controller, 1s metrics collector, and synthetic load generator."""
    faults = FaultRegistry()
    collector = TelemetryCollector()
    stop_event = threading.Event()

    storage_app = build_service_app("storage", faults, collector, {})
    payments_app = build_service_app(
        "payments", faults, collector, {"storage": f"http://127.0.0.1:{SERVICE_PORTS['storage']}"}
    )
    inventory_app = build_service_app(
        "inventory", faults, collector, {"storage": f"http://127.0.0.1:{SERVICE_PORTS['storage']}"}
    )
    orders_app = build_service_app(
        "orders",
        faults,
        collector,
        {
            "payments": f"http://127.0.0.1:{SERVICE_PORTS['payments']}",
            "inventory": f"http://127.0.0.1:{SERVICE_PORTS['inventory']}",
        },
    )
    gateway_app = build_service_app(
        "gateway", faults, collector, {"orders": f"http://127.0.0.1:{SERVICE_PORTS['orders']}"}
    )
    ctrl_app = create_controller_app(faults, collector)

    for app_obj, port in [
        (storage_app, SERVICE_PORTS["storage"]),
        (payments_app, SERVICE_PORTS["payments"]),
        (inventory_app, SERVICE_PORTS["inventory"]),
        (orders_app, SERVICE_PORTS["orders"]),
        (gateway_app, SERVICE_PORTS["gateway"]),
        (ctrl_app, 8100),
    ]:
        _serve_in_thread(app_obj, port)

    def _load_loop() -> None:
        time.sleep(1.0)
        with httpx.Client(timeout=2.0) as client:
            while not stop_event.is_set():
                try:
                    client.get(f"http://127.0.0.1:{SERVICE_PORTS['gateway']}/work")
                except Exception:
                    pass
                time.sleep(load_interval_s)

    def _metrics_loop() -> None:
        while not stop_event.is_set():
            time.sleep(1.0)
            collector.flush_second()

    threading.Thread(target=_load_loop, daemon=True).start()
    threading.Thread(target=_metrics_loop, daemon=True).start()
    return faults, collector, stop_event


def main() -> int:
    print("Starting FaultLine Toy Live Chaos Lab on 127.0.0.1:8100-8105 (Ctrl+C to stop)...")
    _, _, stop_event = start_lab()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop_event.set()
        print("Stopped toy live chaos lab.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
