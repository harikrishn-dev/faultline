"""Bounded, auto-expiring fault state for the toy local chaos lab."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Literal

FaultType = Literal["latency", "error_rate", "cpu", "memory"]


@dataclass
class ActiveFault:
    service: str
    fault_type: FaultType
    intensity: float
    started_at: float
    expires_at: float


class FaultRegistry:
    """Thread-safe, bounded, auto-expiring fault registry with stop-all support."""

    MAX_DURATION_S = 120.0
    MAX_INTENSITY = 10.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._faults: dict[str, ActiveFault] = {}

    def inject(
        self,
        service: str,
        fault_type: FaultType,
        intensity: float = 1.0,
        duration_s: float = 30.0,
    ) -> ActiveFault:
        bounded_dur = max(1.0, min(float(duration_s), self.MAX_DURATION_S))
        bounded_int = max(0.1, min(float(intensity), self.MAX_INTENSITY))
        now = time.time()
        f = ActiveFault(
            service=service,
            fault_type=fault_type,
            intensity=bounded_int,
            started_at=now,
            expires_at=now + bounded_dur,
        )
        with self._lock:
            self._faults[service] = f
        return f

    def get(self, service: str) -> ActiveFault | None:
        now = time.time()
        with self._lock:
            f = self._faults.get(service)
            if f is None:
                return None
            if f.expires_at <= now:
                del self._faults[service]
                return None
            return f

    def list_active(self) -> list[ActiveFault]:
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._faults.items() if v.expires_at <= now]
            for k in expired:
                del self._faults[k]
            return list(self._faults.values())

    def stop_all(self) -> int:
        with self._lock:
            n = len(self._faults)
            self._faults.clear()
            return n
