"""In-process telemetry collector (1 s metrics, structured logs, propagated trace spans) for toy lab."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from faultline.ingest.schema import IncidentCase, ValidationReport

LAB_SERVICES = ("gateway", "orders", "inventory", "payments", "storage")


@dataclass
class TelemetryCollector:
    """Collects 1-second metrics, structured logs, and trace spans from the 5 toy lab services."""

    max_rows: int = 3600

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.metrics_rows: deque[dict[str, float]] = deque(maxlen=self.max_rows)
        self.logs: deque[dict[str, Any]] = deque(maxlen=20000)
        self.traces: deque[dict[str, Any]] = deque(maxlen=50000)
        self._window_lat: dict[str, list[float]] = {s: [] for s in LAB_SERVICES}
        self._window_err: dict[str, int] = {s: 0 for s in LAB_SERVICES}
        self._window_req: dict[str, int] = {s: 0 for s in LAB_SERVICES}
        self._cpu_extra: dict[str, float] = {s: 0.0 for s in LAB_SERVICES}
        self._mem_extra: dict[str, float] = {s: 0.0 for s in LAB_SERVICES}

    def record_span(
        self,
        trace_id: str,
        span_id: str,
        parent_span_id: str,
        service: str,
        operation: str,
        duration_ms: float,
        status_code: int,
        cpu_bump: float = 0.0,
        mem_bump: float = 0.0,
    ) -> None:
        now = time.time()
        with self._lock:
            self.traces.append(
                {
                    "timestamp": now,
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "parent_span_id": parent_span_id,
                    "service": service,
                    "operation": operation,
                    "duration_ms": duration_ms,
                    "status_code": status_code,
                }
            )
            self._window_lat[service].append(duration_ms)
            self._window_req[service] += 1
            if status_code != 0:
                self._window_err[service] += 1
                self.logs.append(
                    {
                        "timestamp": now,
                        "service": service,
                        "message": f"ERROR trace={trace_id} op={operation} status={status_code}",
                    }
                )
            else:
                self.logs.append(
                    {
                        "timestamp": now,
                        "service": service,
                        "message": f"INFO trace={trace_id} op={operation} ok dur_ms={duration_ms:.1f}",
                    }
                )
            self._cpu_extra[service] = max(self._cpu_extra[service], cpu_bump)
            self._mem_extra[service] = max(self._mem_extra[service], mem_bump)

    def flush_second(self, rng: np.random.Generator | None = None) -> dict[str, float]:
        """Emit one 1-second metrics row across all 5 lab services."""
        r = rng or np.random.default_rng()
        now = time.time()
        row: dict[str, float] = {"time": now}
        with self._lock:
            for svc in LAB_SERVICES:
                lats = self._window_lat[svc]
                n_req = self._window_req[svc]
                n_err = self._window_err[svc]
                row[f"{svc}_latency-90"] = float(np.percentile(lats, 90)) if lats else float(r.normal(8.0, 0.8))
                row[f"{svc}_error"] = float(n_err / max(1, n_req))
                row[f"{svc}_cpu"] = float(max(1.0, r.normal(12.0, 1.0) + self._cpu_extra[svc]))
                row[f"{svc}_mem"] = float(max(32.0, r.normal(96.0, 2.0) + self._mem_extra[svc]))
                self._window_lat[svc] = []
                self._window_err[svc] = 0
                self._window_req[svc] = 0
                self._cpu_extra[svc] = 0.0
                self._mem_extra[svc] = 0.0
            self.metrics_rows.append(row)
        return row

    def to_incident_case(self, opaque_id: str = "fl_lab_live01") -> IncidentCase:
        """Snapshot collected telemetry into a leakage-free IncidentCase (toy environment)."""
        with self._lock:
            m_df = pd.DataFrame(list(self.metrics_rows))
            l_df = pd.DataFrame(list(self.logs)) if self.logs else None
            t_df = pd.DataFrame(list(self.traces)) if self.traces else None

        metric_map = {
            svc: [f"{svc}_cpu", f"{svc}_mem", f"{svc}_latency-90", f"{svc}_error"]
            for svc in LAB_SERVICES
        }
        t_start = float(m_df["time"].iloc[0]) if len(m_df) else time.time()
        t_end = float(m_df["time"].iloc[-1]) if len(m_df) else t_start
        return IncidentCase(
            opaque_id=opaque_id,
            suite="LAB",
            system="toy_lab",
            services=list(LAB_SERVICES),
            time_start_s=t_start,
            time_end_s=t_end,
            metrics=m_df,
            metric_map=metric_map,
            logs=l_df,
            traces=t_df,
            validation=ValidationReport(
                opaque_id=opaque_id,
                valid=len(m_df) >= 10,
                n_services=len(LAB_SERVICES),
                n_metric_series=len(LAB_SERVICES) * 4,
                n_timesteps=len(m_df),
                has_logs=l_df is not None and len(l_df) > 0,
                n_log_events=len(l_df) if l_df is not None else 0,
                has_traces=t_df is not None and len(t_df) > 0,
                n_trace_spans=len(t_df) if t_df is not None else 0,
            ),
            metadata={"system_name": "FaultLine Toy Live Chaos Lab", "environment": "toy_local_chaos_lab"},
        )
