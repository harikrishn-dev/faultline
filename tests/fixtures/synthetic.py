"""Labelled synthetic test fixtures for CI (zero dataset download required).

All data generated here is explicitly synthetic and used strictly in automated tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faultline.ingest.schema import CropMetadata, GroundTruthRecord, IncidentCase, ValidationReport


def make_synthetic_case(
    opaque_id: str = "fl_synth_000001",
    services: list[str] | None = None,
    culprit: str = "payments",
    duration_s: int = 720,
    onset_offset_s: int = 360,
    fault_magnitude: float = 8.0,
    include_logs: bool = True,
    include_traces: bool = True,
    seed: int = 123,
) -> tuple[IncidentCase, GroundTruthRecord]:
    """Generate a synthetic multi-modal microservice incident with known onset and culprit."""
    rng = np.random.default_rng(seed)
    services = services or ["gateway", "orders", "inventory", "payments", "storage"]
    t0 = 1_700_000_000.0
    times = t0 + np.arange(duration_s, dtype=np.float64)
    inject_time = t0 + float(onset_offset_s)

    data: dict[str, np.ndarray] = {"time": times}
    metric_map: dict[str, list[str]] = {}

    for svc in services:
        cpu = rng.normal(25.0, 2.0, size=duration_s)
        lat = rng.normal(20.0, 2.5, size=duration_s)
        err = np.clip(rng.normal(0.05, 0.02, size=duration_s), 0.0, None)
        mem = rng.normal(200.0, 5.0, size=duration_s)

        if svc == culprit:
            cpu[onset_offset_s:] += fault_magnitude * 3.0
            lat[onset_offset_s:] += fault_magnitude * 15.0
            err[onset_offset_s:] += fault_magnitude * 0.5
        elif svc == services[0] and culprit != services[0]:
            # Downstream caller sees mild propagated latency after culprit
            lat[onset_offset_s + 5 :] += fault_magnitude * 3.0

        cols = [f"{svc}_cpu", f"{svc}_latency-90", f"{svc}_error", f"{svc}_mem"]
        data[cols[0]] = cpu
        data[cols[1]] = lat
        data[cols[2]] = err
        data[cols[3]] = mem
        metric_map[svc] = cols

    metrics_df = pd.DataFrame(data)

    logs_df: pd.DataFrame | None = None
    if include_logs:
        log_rows = []
        for s in range(0, duration_s, 10):
            ts = t0 + s
            for svc in services:
                log_rows.append((ts, svc, f"INFO request ok id={s}"))
            if s >= onset_offset_s:
                for k in range(3):
                    log_rows.append(
                        (ts + k * 0.1, culprit, f"ERROR upstream timeout code=504 req={s}_{k}")
                    )
        logs_df = pd.DataFrame(log_rows, columns=["timestamp", "service", "message"])

    traces_df: pd.DataFrame | None = None
    if include_traces:
        # Build call edges dynamically from services list
        root_svc = "frontend" if "frontend" in services else ("gateway" if "gateway" in services else services[0])
        others = [x for x in services if x != root_svc]
        edges = []
        for idx, callee in enumerate(others):
            caller = root_svc if idx < 2 else others[idx - 2]
            edges.append((caller, callee))
        trace_rows = []
        span_counter = 1
        for s in range(0, duration_s, 5):
            ts = t0 + s
            is_post = s >= onset_offset_s
            root_id = f"sp_{span_counter}"
            span_counter += 1
            trace_rows.append(
                (ts, root_id, "", root_svc, "GET /checkout", 45.0 + (80.0 if is_post else 0.0), 0)
            )
            parent_map = {root_svc: root_id}
            for caller, callee in edges:
                if caller not in services or callee not in services:
                    continue
                sid = f"sp_{span_counter}"
                span_counter += 1
                pid = parent_map.get(caller, root_id)
                dur = 12.0 + float(rng.uniform(0, 3))
                status = 0
                if is_post and callee == culprit:
                    dur += 250.0
                    status = 2
                elif is_post and caller == culprit:
                    dur += 30.0
                trace_rows.append((ts, sid, pid, callee, f"rpc.{callee}", dur, status))
                parent_map[callee] = sid
        traces_df = pd.DataFrame(
            trace_rows,
            columns=[
                "timestamp",
                "span_id",
                "parent_span_id",
                "service",
                "operation",
                "duration_ms",
                "status_code",
            ],
        )

    case = IncidentCase(
        opaque_id=opaque_id,
        suite="SYNTH",
        system="synth",
        services=sorted(services),
        time_start_s=float(times[0]),
        time_end_s=float(times[-1]),
        metrics=metrics_df,
        metric_map=metric_map,
        logs=logs_df,
        traces=traces_df,
        validation=ValidationReport(
            opaque_id=opaque_id,
            valid=True,
            n_services=len(services),
            n_metric_series=len(metrics_df.columns) - 1,
            n_timesteps=len(metrics_df),
            has_logs=logs_df is not None,
            n_log_events=len(logs_df) if logs_df is not None else 0,
            has_traces=traces_df is not None,
            n_trace_spans=len(traces_df) if traces_df is not None else 0,
        ),
        metadata={"system_name": "Synthetic Fixture", "is_synthetic_fixture": True},
    )

    truth = GroundTruthRecord(
        opaque_id=opaque_id,
        raw_case_name=f"synth_{culprit}_cpu_1",
        suite="SYNTH",
        dataset="SYNTH-1",
        system="synth",
        system_name="Synthetic Fixture",
        root_cause_service=culprit,
        mapped_root_cause_service=culprit,
        fault="cpu",
        fault_description="Synthetic CPU+latency fault",
        inject_time_s=inject_time,
        crop=CropMetadata(
            seed=seed,
            original_start_s=float(times[0]),
            original_end_s=float(times[-1]),
            cropped_start_s=float(times[0]),
            cropped_end_s=float(times[-1]),
            pre_onset_s=float(onset_offset_s),
            post_onset_s=float(duration_s - onset_offset_s),
            onset_relative_position=float(onset_offset_s / duration_s),
        ),
    )
    return case, truth


def write_synthetic_rcaeval_dir(tmp_path: Path, raw_name: str = "re2ob_checkoutservice_cpu_1") -> tuple[Path, dict]:
    """Write a synthetic RCAEval-formatted folder on disk to test the real Parquet loader."""
    case, truth = make_synthetic_case(
        services=["adservice", "checkoutservice", "frontend", "paymentservice"],
        culprit="checkoutservice",
        duration_s=1440,
        onset_offset_s=720,
        seed=7,
    )
    case_dir = tmp_path / raw_name
    case_dir.mkdir(parents=True, exist_ok=True)
    case.metrics.to_parquet(case_dir / "metrics.parquet", index=False)
    (case_dir / "inject_time.txt").write_text(str(int(truth.inject_time_s)), encoding="utf-8")

    assert case.logs is not None
    logs_raw = case.logs.rename(columns={"service": "container_name"})
    logs_raw.to_parquet(case_dir / "logs.parquet", index=False)

    assert case.traces is not None
    traces_raw = pd.DataFrame(
        {
            "time": "12:00",
            "traceID": "t1",
            "spanID": case.traces["span_id"],
            "serviceName": case.traces["service"].replace({"frontend": "frontendservice"}),
            "methodName": "call",
            "operationName": case.traces["operation"],
            "parentSpanID": case.traces["parent_span_id"],
            "startTimeMillis": (case.traces["timestamp"] * 1000).astype("int64"),
            "startTime": (case.traces["timestamp"] * 1_000_000).astype("int64"),
            "duration": (case.traces["duration_ms"] * 1000).astype("int64"),
            "statusCode": case.traces["status_code"],
        }
    )
    traces_raw.to_parquet(case_dir / "traces.parquet", index=False)

    row = {
        "case": raw_name,
        "dataset": "RE2-OB",
        "suite": "RE2",
        "system": "ob",
        "system_name": "Online Boutique",
        "root_cause_service": "checkoutservice",
        "fault": "cpu",
        "fault_description": "CPU stress",
        "inject_time": int(truth.inject_time_s),
        "has_logs": True,
        "has_traces": True,
    }
    return tmp_path, row
