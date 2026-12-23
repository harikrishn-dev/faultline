"""Single-case telemetry loader with validation, opaque IDs, and seeded random cropping."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from faultline.ingest.schema import CropMetadata, GroundTruthRecord, IncidentCase, ValidationReport

MIN_PRE_ONSET_S = 240.0  # Hard Rule 4: always keep at least 4 minutes before true onset
MAX_PRE_ONSET_S = 600.0
MIN_POST_ONSET_S = 240.0
MAX_POST_ONSET_S = 600.0

# Canonical service aliases observed in RCAEval traces vs metrics
TRACE_SERVICE_ALIASES: dict[str, str] = {
    "frontendservice": "frontend",
}

# Non-service infrastructure / placeholder metric prefixes to exclude from service lists
EXCLUDED_SERVICE_PREFIXES: set[str] = {
    "PassthroughCluster",
    "main",
    "frontend-external",
    "rabbitmq-exporter",
}


def make_opaque_id(suite: str, raw_case_name: str, salt: str = "faultline-v1") -> str:
    """Create a deterministic opaque case ID that reveals neither service nor fault."""
    digest = hashlib.sha256(f"{salt}:{raw_case_name}".encode()).hexdigest()[:10]
    return f"fl_{suite.lower()}_{digest}"


def map_db_service(service: str) -> str:
    """Map database service suffix (-db) to its owning service, matching RCAEval scoring."""
    if service.endswith("-db") and len(service) > 3:
        return service[:-3]
    return service


def parse_metric_column(col: str) -> tuple[str, str] | None:
    """Parse '<service>_<metric>' into (service, metric_name)."""
    if col == "time" or "_" not in col:
        return None
    service, metric = col.split("_", 1)
    if not service or not metric:
        return None
    return service, metric


def compute_seeded_crop(
    time_start_s: float,
    time_end_s: float,
    inject_time_s: float,
    raw_case_name: str,
    base_seed: int = 42,
) -> CropMetadata:
    """Compute a deterministic seeded random crop keeping >= 4 minutes before true onset."""
    case_seed = (
        int(hashlib.sha256(f"{base_seed}:{raw_case_name}".encode()).hexdigest()[:8], 16)
        % (2**31 - 1)
    )
    rng = np.random.default_rng(case_seed)

    avail_pre = max(0.0, inject_time_s - time_start_s)
    avail_post = max(0.0, time_end_s - inject_time_s)

    if avail_pre <= MIN_PRE_ONSET_S:
        pre_s = avail_pre
    else:
        hi_pre = min(avail_pre, MAX_PRE_ONSET_S)
        pre_s = float(rng.uniform(MIN_PRE_ONSET_S, hi_pre)) if hi_pre > MIN_PRE_ONSET_S else avail_pre

    if avail_post <= MIN_POST_ONSET_S:
        post_s = avail_post
    else:
        hi_post = min(avail_post, MAX_POST_ONSET_S)
        post_s = float(rng.uniform(MIN_POST_ONSET_S, hi_post)) if hi_post > MIN_POST_ONSET_S else avail_post

    cropped_start = max(time_start_s, inject_time_s - pre_s)
    cropped_end = min(time_end_s, inject_time_s + post_s)
    total = max(1e-6, cropped_end - cropped_start)
    rel_pos = (inject_time_s - cropped_start) / total

    return CropMetadata(
        seed=case_seed,
        original_start_s=float(time_start_s),
        original_end_s=float(time_end_s),
        cropped_start_s=float(cropped_start),
        cropped_end_s=float(cropped_end),
        pre_onset_s=float(inject_time_s - cropped_start),
        post_onset_s=float(cropped_end - inject_time_s),
        onset_relative_position=float(rel_pos),
    )


def _normalize_timestamps_to_seconds(series: pd.Series) -> pd.Series:
    """Ensure timestamps are float Unix seconds (handles ms or us automatically)."""
    vals = pd.to_numeric(series, errors="coerce").astype("float64")
    med = float(vals.dropna().median()) if not vals.dropna().empty else 0.0
    if med > 1e14:  # microseconds
        return vals / 1e6
    if med > 1e11:  # milliseconds
        return vals / 1e3
    return vals


def load_case_with_truth(
    data_dir: Path,
    case_row: pd.Series | dict,
    crop_seed: int = 42,
    load_logs: bool = True,
    load_traces: bool = True,
    max_trace_rows: int | None = None,
) -> tuple[IncidentCase, GroundTruthRecord]:
    """Load one RCAEval case into memory, validate, crop, and strip labels from IncidentCase."""
    raw_name = str(case_row["case"])
    suite = str(case_row["suite"])
    dataset = str(case_row["dataset"])
    system = str(case_row["system"])
    system_name = str(case_row.get("system_name", system))
    rc_service = str(case_row["root_cause_service"])
    fault = str(case_row["fault"])
    fault_desc = str(case_row.get("fault_description", fault))
    opaque_id = make_opaque_id(suite, raw_name)

    case_dir = data_dir / raw_name
    metrics_path = case_dir / "metrics.parquet"
    inject_path = case_dir / "inject_time.txt"

    report = ValidationReport(opaque_id=opaque_id)

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.parquet for {opaque_id}")

    if inject_path.exists():
        inject_time_s = float(inject_path.read_text(encoding="utf-8").strip())
    else:
        inject_time_s = float(case_row["inject_time"])

    # Load and validate metrics
    metrics_df = pd.read_parquet(metrics_path)
    if "time" not in metrics_df.columns:
        raise ValueError(f"Missing 'time' column in metrics for {opaque_id}")

    metrics_df["time"] = _normalize_timestamps_to_seconds(metrics_df["time"])
    metrics_df = metrics_df.dropna(subset=["time"]).sort_values("time")

    n_before = len(metrics_df)
    metrics_df = metrics_df.drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)
    report.duplicate_timestamps_dropped = n_before - len(metrics_df)

    orig_start = float(metrics_df["time"].iloc[0])
    orig_end = float(metrics_df["time"].iloc[-1])

    crop = compute_seeded_crop(
        time_start_s=orig_start,
        time_end_s=orig_end,
        inject_time_s=inject_time_s,
        raw_case_name=raw_name,
        base_seed=crop_seed,
    )

    metrics_df = metrics_df[
        (metrics_df["time"] >= crop.cropped_start_s) & (metrics_df["time"] <= crop.cropped_end_s)
    ].reset_index(drop=True)

    if len(metrics_df) < 10:
        report.valid = False
        report.errors.append(f"Too few metric timesteps after crop: {len(metrics_df)}")

    diffs = np.diff(metrics_df["time"].to_numpy(dtype=np.float64))
    report.max_timestamp_gap_s = float(np.max(diffs)) if len(diffs) > 0 else 0.0
    if report.max_timestamp_gap_s > 10.0:
        report.warnings.append(f"Timestamp gap of {report.max_timestamp_gap_s:.1f}s detected")

    # Map services to metric columns
    metric_map: dict[str, list[str]] = {}
    keep_cols = ["time"]
    for col in metrics_df.columns:
        parsed = parse_metric_column(col)
        if parsed is None:
            continue
        svc, _ = parsed
        if svc in EXCLUDED_SERVICE_PREFIXES:
            continue
        metric_map.setdefault(svc, []).append(col)
        keep_cols.append(col)

    metrics_df = metrics_df[keep_cols]
    metric_vals = metrics_df.drop(columns=["time"]).to_numpy(dtype=np.float64, copy=False)
    report.nan_fraction = (
        float(np.isnan(metric_vals).mean()) if metric_vals.size > 0 else 0.0
    )
    report.n_timesteps = len(metrics_df)
    report.n_metric_series = len(keep_cols) - 1

    # Load logs if present and requested
    logs_df: pd.DataFrame | None = None
    logs_path = case_dir / "logs.parquet"
    if load_logs and logs_path.exists():
        try:
            raw_logs = pd.read_parquet(logs_path)
            col_ts = "timestamp" if "timestamp" in raw_logs.columns else "time"
            col_svc = "container_name" if "container_name" in raw_logs.columns else "service"
            col_msg = "message" if "message" in raw_logs.columns else raw_logs.columns[-1]
            if col_ts in raw_logs.columns and col_svc in raw_logs.columns:
                ts = _normalize_timestamps_to_seconds(raw_logs[col_ts])
                mask = (ts >= crop.cropped_start_s) & (ts <= crop.cropped_end_s)
                logs_df = pd.DataFrame(
                    {
                        "timestamp": ts[mask].to_numpy(dtype=np.float64),
                        "service": raw_logs.loc[mask, col_svc].astype(str).to_numpy(),
                        "message": raw_logs.loc[mask, col_msg].astype(str).to_numpy(),
                    }
                )
                report.has_logs = len(logs_df) > 0
                report.n_log_events = len(logs_df)
            else:
                report.warnings.append("Logs parquet missing expected timestamp/container_name columns")
        except Exception as exc:
            report.warnings.append(f"Failed to read logs.parquet: {exc}")

    # Load traces with PyArrow column projection for low RAM
    traces_df: pd.DataFrame | None = None
    traces_path = case_dir / "traces.parquet"
    if load_traces and traces_path.exists():
        try:
            pf = pq.ParquetFile(traces_path)
            avail = set(pf.schema.names)
            wanted = [
                c
                for c in [
                    "spanID",
                    "parentSpanID",
                    "serviceName",
                    "operationName",
                    "startTimeMillis",
                    "startTime",
                    "duration",
                    "statusCode",
                ]
                if c in avail
            ]
            raw_traces = pf.read(columns=wanted).to_pandas()
            ts_col = "startTimeMillis" if "startTimeMillis" in raw_traces.columns else "startTime"
            ts = _normalize_timestamps_to_seconds(raw_traces[ts_col])
            mask = (ts >= crop.cropped_start_s) & (ts <= crop.cropped_end_s)
            sub = raw_traces.loc[mask]
            if max_trace_rows is not None and len(sub) > max_trace_rows:
                sub = sub.iloc[:max_trace_rows]
                ts_sub = ts.loc[sub.index]
            else:
                ts_sub = ts.loc[mask]

            # Normalize service names to match metrics where aliased
            svc_series = sub["serviceName"].astype(str)
            if "frontend" in metric_map:
                svc_series = svc_series.replace(TRACE_SERVICE_ALIASES)

            # Duration in RCAEval Jaeger spans is microseconds -> convert to ms
            dur_raw = pd.to_numeric(sub["duration"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            dur_ms = dur_raw / 1000.0 if float(np.nanmedian(dur_raw)) > 100.0 else dur_raw

            status_col = (
                pd.to_numeric(sub["statusCode"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
                if "statusCode" in sub.columns
                else np.zeros(len(sub), dtype=np.int32)
            )
            op_col = (
                sub["operationName"].astype(str).to_numpy()
                if "operationName" in sub.columns
                else np.full(len(sub), "", dtype=object)
            )
            traces_df = pd.DataFrame(
                {
                    "timestamp": ts_sub.to_numpy(dtype=np.float64),
                    "span_id": sub["spanID"].astype(str).to_numpy(),
                    "parent_span_id": sub["parentSpanID"].astype(str).to_numpy(),
                    "service": svc_series.to_numpy(),
                    "operation": op_col,
                    "duration_ms": dur_ms,
                    "status_code": status_col,
                }
            )
            report.has_traces = len(traces_df) > 0
            report.n_trace_spans = len(traces_df)
        except Exception as exc:
            report.warnings.append(f"Failed to read traces.parquet: {exc}")

    services = sorted(metric_map.keys())
    report.n_services = len(services)

    case = IncidentCase(
        opaque_id=opaque_id,
        suite=suite,
        system=system,
        services=services,
        time_start_s=float(metrics_df["time"].iloc[0]) if len(metrics_df) else crop.cropped_start_s,
        time_end_s=float(metrics_df["time"].iloc[-1]) if len(metrics_df) else crop.cropped_end_s,
        metrics=metrics_df,
        metric_map=metric_map,
        logs=logs_df,
        traces=traces_df,
        validation=report,
        metadata={"system_name": system_name},
    )

    truth = GroundTruthRecord(
        opaque_id=opaque_id,
        raw_case_name=raw_name,
        suite=suite,
        dataset=dataset,
        system=system,
        system_name=system_name,
        root_cause_service=rc_service,
        mapped_root_cause_service=map_db_service(rc_service),
        fault=fault,
        fault_description=fault_desc,
        inject_time_s=inject_time_s,
        crop=crop,
    )

    return case, truth


def load_case_for_inference(
    data_dir: Path,
    case_row: pd.Series | dict,
    crop_seed: int = 42,
    load_logs: bool = True,
    load_traces: bool = True,
) -> IncidentCase:
    """Public inference entrypoint: returns ONLY IncidentCase, discarding ground truth."""
    case, _ = load_case_with_truth(
        data_dir=data_dir,
        case_row=case_row,
        crop_seed=crop_seed,
        load_logs=load_logs,
        load_traces=load_traces,
    )
    return case
