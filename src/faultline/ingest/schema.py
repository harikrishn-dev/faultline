"""Typed schemas for telemetry ingestion and strict evaluation-only ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field


class ValidationReport(BaseModel):
    """Validation diagnostics for a single ingested incident case."""

    opaque_id: str
    valid: bool = True
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    n_services: int = 0
    n_metric_series: int = 0
    n_timesteps: int = 0
    duplicate_timestamps_dropped: int = 0
    max_timestamp_gap_s: float = 0.0
    nan_fraction: float = 0.0
    has_logs: bool = False
    n_log_events: int = 0
    has_traces: bool = False
    n_trace_spans: int = 0


class CropMetadata(BaseModel):
    """Records the seeded random window crop (evaluation-only)."""

    seed: int
    original_start_s: float
    original_end_s: float
    cropped_start_s: float
    cropped_end_s: float
    pre_onset_s: float
    post_onset_s: float
    onset_relative_position: float


class GroundTruthRecord(BaseModel):
    """Evaluation-only record. NEVER passed to onset estimators, rankers, or evidence."""

    opaque_id: str
    raw_case_name: str
    suite: str
    dataset: str
    system: str
    system_name: str
    root_cause_service: str
    mapped_root_cause_service: str
    fault: str
    fault_description: str
    inject_time_s: float
    crop: CropMetadata


@dataclass
class IncidentCase:
    """Leakage-free inference container for a single incident case.

    Contains ONLY observable telemetry within the cropped window and opaque metadata.
    Never stores inject_time, raw case folder name, root_cause_service, or fault label.
    """

    opaque_id: str
    suite: str
    system: str
    services: list[str]
    time_start_s: float
    time_end_s: float
    metrics: pd.DataFrame  # columns: ['time', '<service>_<metric>', ...]
    metric_map: dict[str, list[str]]  # service -> list of metric column names
    logs: pd.DataFrame | None = None  # columns: ['timestamp', 'service', 'message']
    traces: pd.DataFrame | None = None  # columns: ['timestamp', 'span_id', 'parent_span_id', 'service', 'operation', 'duration_ms', 'status_code']
    validation: ValidationReport | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_logs(self) -> bool:
        return self.logs is not None and len(self.logs) > 0

    @property
    def has_traces(self) -> bool:
        return self.traces is not None and len(self.traces) > 0

    @property
    def duration_s(self) -> float:
        return float(self.time_end_s - self.time_start_s)
