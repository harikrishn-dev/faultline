"""FastAPI backend for FaultLine incident root-cause analysis workbench.

Security defaults:
- Binds to 127.0.0.1 by default (see run_api).
- Allow-listed opaque case IDs only (no filesystem paths accepted from clients).
- Strict Pydantic request validation & CORS restricted to localhost origins.
- Fault injection endpoints restricted to local loopback clients.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from faultline.evidence import build_evidence
from faultline.graph import build_service_graph
from faultline.ingest import IncidentCase, load_case_with_truth, make_opaque_id
from faultline.onset import OnsetDistribution, estimate_onset
from faultline.rankers import OnsetMarginalisedEnsemble, get_ranker
from faultline.report import render_incident_markdown
from faultline.trust import run_trust_lab

OPAQUE_ID_RE = re.compile(r"^[a-z0-9_]{3,64}$")
ALLOWED_METHODS = {
    "random",
    "n_sigma",
    "baro_iqr",
    "alert_count",
    "graph_ppr",
    "ensemble_marginalised",
}


class RankRequest(BaseModel):
    method: Literal[
        "random",
        "n_sigma",
        "baro_iqr",
        "alert_count",
        "graph_ppr",
        "ensemble_marginalised",
    ] = "ensemble_marginalised"
    onset_mode: Literal["estimated", "manual"] = "estimated"
    offset_s: int = Field(default=0, ge=-300, le=300)
    sources: list[Literal["metrics", "logs", "traces"]] = Field(
        default=["metrics", "logs", "traces"]
    )
    run_trust: bool = False


class LabFaultRequest(BaseModel):
    service: Literal["gateway", "orders", "inventory", "payments", "storage"]
    fault_type: Literal["latency", "error_rate", "cpu", "memory"]
    intensity: float = Field(default=1.0, gt=0.0, le=10.0)
    duration_s: int = Field(default=30, ge=5, le=120)


class CaseRegistry:
    """Allow-listed registry mapping opaque IDs to local cases without exposing paths."""

    def __init__(self, data_dir: Path, results_dir: Path, crop_seed: int = 42) -> None:
        self.data_dir = data_dir
        self.results_dir = results_dir
        self.crop_seed = crop_seed
        self._index: dict[str, dict[str, Any]] = {}
        self._synthetic_cases: dict[str, tuple[IncidentCase, dict[str, Any]]] = {}
        self.refresh()

    def register_synthetic(self, case: IncidentCase, truth_reveal: dict[str, Any]) -> None:
        self._synthetic_cases[case.opaque_id] = (case, truth_reveal)

    def refresh(self) -> None:
        self._index.clear()
        cases_pq = self.data_dir / "cases.parquet"
        if not cases_pq.exists():
            return
        df = pd.read_parquet(cases_pq)
        for row in df.itertuples(index=False):
            raw_name = str(row.case)
            if not (self.data_dir / raw_name / "metrics.parquet").exists():
                continue
            suite = str(row.suite)
            oid = make_opaque_id(suite, raw_name)
            self._index[oid] = row._asdict()

    def list_cases(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for oid, (c, _) in self._synthetic_cases.items():
            out.append(
                {
                    "opaque_id": oid,
                    "suite": c.suite,
                    "system": c.system,
                    "system_name": c.metadata.get("system_name", c.system),
                    "n_services": len(c.services),
                    "duration_s": round(c.duration_s, 1),
                    "has_logs": c.has_logs,
                    "has_traces": c.has_traces,
                }
            )
        for oid, row in sorted(self._index.items()):
            out.append(
                {
                    "opaque_id": oid,
                    "suite": str(row["suite"]),
                    "system": str(row["system"]),
                    "system_name": str(row.get("system_name", row["system"])),
                    "n_services": int(row.get("n_metrics", 0)),
                    "duration_s": round(float(row.get("duration_minutes", 0.0)) * 60.0, 1),
                    "has_logs": bool(row.get("has_logs", False)),
                    "has_traces": bool(row.get("has_traces", False)),
                }
            )
        return out

    def load(
        self, opaque_id: str, sources: list[str] | None = None
    ) -> tuple[IncidentCase, dict[str, Any]]:
        if not OPAQUE_ID_RE.match(opaque_id):
            raise HTTPException(status_code=400, detail="Invalid case ID format")
        use_logs = sources is None or "logs" in sources
        use_traces = sources is None or "traces" in sources

        if opaque_id in self._synthetic_cases:
            c, rev = self._synthetic_cases[opaque_id]
            filtered = IncidentCase(
                opaque_id=c.opaque_id,
                suite=c.suite,
                system=c.system,
                services=c.services,
                time_start_s=c.time_start_s,
                time_end_s=c.time_end_s,
                metrics=c.metrics,
                metric_map=c.metric_map,
                logs=c.logs if use_logs else None,
                traces=c.traces if use_traces else None,
                validation=c.validation,
                metadata=c.metadata,
            )
            return filtered, rev

        if opaque_id not in self._index:
            raise HTTPException(status_code=404, detail="Case ID not in allow-list")

        row = self._index[opaque_id]
        case, truth = load_case_with_truth(
            self.data_dir,
            row,
            crop_seed=self.crop_seed,
            load_logs=use_logs,
            load_traces=use_traces,
        )
        reveal = {
            "root_cause_service": truth.root_cause_service,
            "mapped_root_cause_service": truth.mapped_root_cause_service,
            "fault": truth.fault,
            "fault_description": truth.fault_description,
            "inject_time_s": truth.inject_time_s,
            "inject_offset_s": round(truth.inject_time_s - case.time_start_s, 1),
        }
        return case, reveal


def _require_loopback(request: Request) -> None:
    host = request.client.host if request.client else ""
    if host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="Lab fault endpoints are local-only")


def create_app(
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    lab_controller_url: str | None = None,
) -> FastAPI:
    d_dir = data_dir or Path(os.environ.get("FAULTLINE_DATA_DIR", "data/rcaeval"))
    r_dir = results_dir or Path(os.environ.get("FAULTLINE_RESULTS_DIR", "results"))
    lab_url = lab_controller_url or os.environ.get("FAULTLINE_LAB_URL", "http://127.0.0.1:8100")

    app = FastAPI(
        title="FaultLine API",
        version="0.1.0",
        description="Incident root-cause analysis workbench API (local-only defaults).",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:4173",
            "http://localhost:4173",
        ],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    registry = CaseRegistry(data_dir=d_dir, results_dir=r_dir)
    app.state.registry = registry
    app.state.lab_faults = {}
    app.state.lab_incidents = []

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "cases_available": len(registry.list_cases()),
            "results_available": (r_dir / "eval_summary.json").exists(),
        }

    @app.get("/api/cases")
    def list_cases(limit: int = Query(default=100, ge=1, le=1000)) -> dict[str, Any]:
        items = registry.list_cases()
        return {"total": len(items), "cases": items[:limit]}

    @app.get("/api/cases/{case_id}/timeline")
    def get_timeline(case_id: str, reveal: bool = Query(default=False)) -> dict[str, Any]:
        case, truth_rev = registry.load(case_id, sources=["metrics"])
        onset: OnsetDistribution = estimate_onset(case)

        times = case.metrics["time"].to_numpy(dtype=np.float64)
        rel_t = (times - case.time_start_s).tolist()
        # Downsample to <= 240 points for crisp UI rendering
        step = max(1, len(rel_t) // 240)
        rel_ds = [round(x, 1) for x in rel_t[::step]]

        # Compute per-service max standardized metric series for overview timeline
        series: dict[str, list[float]] = {}
        ref_mask = times <= (case.time_start_s + min(120.0, case.duration_s * 0.25))
        for svc in case.services:
            svc_max = np.zeros(len(times), dtype=np.float64)
            for col in case.metric_map.get(svc, []):
                arr = case.metrics[col].to_numpy(dtype=np.float64)
                ref = arr[ref_mask]
                ref = ref[np.isfinite(ref)]
                if len(ref) < 3:
                    continue
                med = float(np.median(ref))
                mad = float(np.median(np.abs(ref - med))) * 1.4826 or float(np.std(ref))
                if mad > 1e-9:
                    z = np.where(np.isfinite(arr), np.abs(arr - med) / mad, 0.0)
                    svc_max = np.maximum(svc_max, np.clip(z, 0.0, 50.0))
            series[svc] = [round(float(v), 2) for v in svc_max[::step]]

        payload: dict[str, Any] = {
            "opaque_id": case.opaque_id,
            "suite": case.suite,
            "system": case.system,
            "system_name": case.metadata.get("system_name", case.system),
            "duration_s": round(case.duration_s, 1),
            "services": case.services,
            "times_rel_s": rel_ds,
            "service_anomaly_series": series,
            "onset": {
                "bin_times_rel_s": [round(t - case.time_start_s, 1) for t in onset.bin_times_s],
                "weights": [round(w, 5) for w in onset.weights],
                "map_rel_s": round(onset.map_onset_s - case.time_start_s, 1),
                "ci_low_rel_s": round(onset.ci_low_s - case.time_start_s, 1),
                "ci_high_rel_s": round(onset.ci_high_s - case.time_start_s, 1),
                "n_anomalous_series": onset.n_anomalous_series,
            },
        }
        if reveal:
            payload["ground_truth"] = truth_rev
        return payload

    @app.get("/api/cases/{case_id}/graph")
    def get_graph(case_id: str) -> dict[str, Any]:
        case, _ = registry.load(case_id, sources=["metrics", "traces"])
        onset = estimate_onset(case)
        g, edge_stats = build_service_graph(case, onset.map_onset_s)
        return {
            "opaque_id": case.opaque_id,
            "has_traces": case.has_traces,
            "nodes": [{"id": n} for n in sorted(g.nodes())],
            "edges": [asdict(e) for e in edge_stats],
        }

    @app.post("/api/cases/{case_id}/rank")
    def rank_case(case_id: str, req: RankRequest) -> dict[str, Any]:
        case, _ = registry.load(case_id, sources=list(req.sources))
        onset = estimate_onset(case)
        base_t = float(
            np.clip(
                onset.map_onset_s + req.offset_s,
                case.time_start_s + 20.0,
                case.time_end_s - 20.0,
            )
        )
        ranker = get_ranker(req.method)
        t0 = time.perf_counter()
        if req.method == "ensemble_marginalised" and req.offset_s == 0 and req.onset_mode == "estimated":
            res = ranker.rank(case, onset)
        else:
            res = ranker.rank(case, base_t)
        rt_ms = (time.perf_counter() - t0) * 1000.0
        evidences = build_evidence(case, res, top_k=5)

        out: dict[str, Any] = {
            "opaque_id": case.opaque_id,
            "method": res.method,
            "onset_rel_s": round(base_t - case.time_start_s, 1),
            "offset_s": req.offset_s,
            "runtime_ms": round(rt_ms, 2),
            "metadata": res.metadata,
            "ranking": [asdict(s) for s in res.scores],
            "evidence": [asdict(e) for e in evidences],
        }
        if req.run_trust:
            trust = run_trust_lab(case, onset.map_onset_s, method=req.method)
            out["trust"] = asdict(trust)
        return out

    @app.get("/api/cases/{case_id}/report.md", response_class=PlainTextResponse)
    def get_report_md(
        case_id: str,
        method: str = Query(default="ensemble_marginalised"),
    ) -> PlainTextResponse:
        if method not in ALLOWED_METHODS:
            raise HTTPException(status_code=400, detail="Unsupported ranking method")
        case, _ = registry.load(case_id)
        onset = estimate_onset(case)
        ranker = get_ranker(method)
        res = ranker.rank(case, onset if isinstance(ranker, OnsetMarginalisedEnsemble) else onset.map_onset_s)
        evidences = build_evidence(case, res, top_k=5)
        trust = run_trust_lab(case, onset.map_onset_s, method=method)
        md = render_incident_markdown(case, onset, res, evidences, trust)
        return PlainTextResponse(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{case_id}_report.md"'},
        )

    @app.get("/api/evaluation/summary")
    def get_eval_summary() -> dict[str, Any]:
        p = r_dir / "eval_summary.json"
        if not p.exists():
            raise HTTPException(status_code=404, detail="Evaluation summary not generated yet")
        data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        return data

    @app.post("/api/lab/faults")
    def inject_lab_fault(req: LabFaultRequest, request: Request) -> dict[str, Any]:
        _require_loopback(request)
        now = time.time()
        record = {
            "service": req.service,
            "fault_type": req.fault_type,
            "intensity": req.intensity,
            "duration_s": req.duration_s,
            "started_at": now,
            "expires_at": now + req.duration_s,
            "environment": "toy_local_chaos_lab",
        }
        # Attempt forwarding to live lab controller if running locally
        forwarded = False
        try:
            body = json.dumps(req.model_dump()).encode("utf-8")
            r = urllib.request.Request(
                f"{lab_url}/faults",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=2):
                forwarded = True
        except Exception:
            forwarded = False

        app.state.lab_faults[req.service] = record
        app.state.lab_incidents.append(record)
        return {"status": "active", "forwarded_to_lab": forwarded, "fault": record}

    @app.delete("/api/lab/faults")
    def stop_all_lab_faults(request: Request) -> dict[str, Any]:
        _require_loopback(request)
        cleared = len(app.state.lab_faults)
        app.state.lab_faults.clear()
        try:
            r = urllib.request.Request(f"{lab_url}/faults", method="DELETE")
            with urllib.request.urlopen(r, timeout=2):
                pass
        except Exception:
            pass
        return {"status": "stopped_all", "cleared_count": cleared}

    @app.get("/api/lab/incidents")
    def list_lab_incidents() -> dict[str, Any]:
        now = time.time()
        active = {k: v for k, v in app.state.lab_faults.items() if v["expires_at"] > now}
        app.state.lab_faults = active
        return {
            "environment": "toy_local_chaos_lab",
            "active_faults": list(active.values()),
            "recent_incidents": app.state.lab_incidents[-25:],
        }

    return app


app = create_app()
