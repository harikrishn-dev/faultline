#!/usr/bin/env python3
"""Export a seeded random draw of real RCAEval cases (including failures) for the static Pages demo."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from faultline.evidence import build_evidence
from faultline.graph import build_service_graph
from faultline.ingest import load_case_with_truth, make_opaque_id
from faultline.onset import estimate_onset
from faultline.rankers import get_ranker
from faultline.report import render_incident_markdown
from faultline.trust import run_trust_lab

DEMO_METHODS = ["ensemble_marginalised", "baro_iqr", "n_sigma", "alert_count", "graph_ppr"]


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    data_dir = Path("data/rcaeval")
    results_dir = Path("results")
    out_path = Path("web/public/demo_bundle.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eval_summary = json.loads((results_dir / "eval_summary.json").read_text(encoding="utf-8"))
    eval_cases = pd.read_csv(results_dir / "eval_cases.csv")
    cases_pq = pd.read_parquet(data_dir / "cases.parquet")
    cases_pq["opaque_id"] = [
        make_opaque_id(str(r.suite), str(r.case)) for r in cases_pq.itertuples(index=False)
    ]

    # Seeded draw of 12 real RE2 + RE3 cases explicitly including failures (ac1 == 0)
    ens_est = eval_cases[
        (eval_cases["method"] == "ensemble_marginalised")
        & (eval_cases["onset_mode"] == "estimated")
        & (eval_cases["suite"].isin(["RE2", "RE3"]))
    ].copy()

    rng = np.random.default_rng(2026)
    hits = ens_est[ens_est["ac1"] == 1.0]["opaque_id"].unique().tolist()
    misses = ens_est[ens_est["ac1"] == 0.0]["opaque_id"].unique().tolist()

    chosen_hits = sorted(rng.choice(hits, size=min(7, len(hits)), replace=False).tolist())
    chosen_misses = sorted(rng.choice(misses, size=min(5, len(misses)), replace=False).tolist())
    chosen_ids = chosen_hits + chosen_misses

    pq_by_oid = {str(r["opaque_id"]): r for r in cases_pq.to_dict(orient="records")}

    demo_cases: list[dict[str, Any]] = []
    for oid in chosen_ids:
        row = pq_by_oid.get(oid)
        if row is None:
            continue
        case, truth = load_case_with_truth(data_dir, row, crop_seed=42)
        onset = estimate_onset(case)

        # Downsample timeline series
        times = case.metrics["time"].to_numpy(dtype=np.float64)
        rel_t = (times - case.time_start_s).tolist()
        step = max(1, len(rel_t) // 160)
        rel_ds = [round(x, 1) for x in rel_t[::step]]

        ref_mask = times <= (case.time_start_s + min(120.0, case.duration_s * 0.25))
        series: dict[str, list[float]] = {}
        svc_peaks: list[tuple[float, str]] = []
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
            svc_peaks.append((float(np.max(svc_max)), svc))
            series[svc] = [round(float(v), 2) for v in svc_max[::step]]

        # Keep top 8 most active services in timeline for compact bundle size
        top_svcs = [s for _, s in sorted(svc_peaks, reverse=True)[:8]]
        compact_series = {s: series[s] for s in top_svcs}

        g, edge_stats = build_service_graph(case, onset.map_onset_s)

        rankings_by_method: dict[str, Any] = {}
        for m in DEMO_METHODS:
            rk = get_ranker(m)
            res = rk.rank(case, onset if m == "ensemble_marginalised" else onset.map_onset_s)
            ev = build_evidence(case, res, top_k=5)
            rankings_by_method[m] = {
                "method": m,
                "ranking": [asdict(s) for s in res.scores[:10]],
                "evidence": [asdict(e) for e in ev],
                "metadata": res.metadata,
            }

        trust = run_trust_lab(case, onset.map_onset_s, method="ensemble_marginalised")
        ens_res = get_ranker("ensemble_marginalised").rank(case, onset)
        ens_ev = build_evidence(case, ens_res, top_k=5)
        report_md = render_incident_markdown(case, onset, ens_res, ens_ev, trust)

        is_failure = oid in chosen_misses
        demo_cases.append(
            {
                "opaque_id": oid,
                "suite": case.suite,
                "system": case.system,
                "system_name": truth.system_name,
                "duration_s": round(case.duration_s, 1),
                "n_services": len(case.services),
                "has_logs": case.has_logs,
                "has_traces": case.has_traces,
                "is_failure_case": is_failure,
                "timeline": {
                    "times_rel_s": rel_ds,
                    "service_anomaly_series": compact_series,
                    "onset": {
                        "bin_times_rel_s": [round(t - case.time_start_s, 1) for t in onset.bin_times_s],
                        "weights": [round(w, 5) for w in onset.weights],
                        "map_rel_s": round(onset.map_onset_s - case.time_start_s, 1),
                        "ci_low_rel_s": round(onset.ci_low_s - case.time_start_s, 1),
                        "ci_high_rel_s": round(onset.ci_high_s - case.time_start_s, 1),
                        "n_anomalous_series": onset.n_anomalous_series,
                    },
                },
                "graph": {
                    "has_traces": case.has_traces,
                    "nodes": [{"id": n} for n in sorted(g.nodes())[:25]],
                    "edges": [asdict(e) for e in sorted(edge_stats, key=lambda x: x.latency_ratio, reverse=True)[:40]],
                },
                "rankings": rankings_by_method,
                "trust": asdict(trust),
                "report_md": report_md,
                "ground_truth": {
                    "root_cause_service": truth.root_cause_service,
                    "mapped_root_cause_service": truth.mapped_root_cause_service,
                    "fault": truth.fault,
                    "fault_description": truth.fault_description,
                    "inject_offset_s": round(truth.inject_time_s - case.time_start_s, 1),
                },
            }
        )

    case_files: list[str] = []
    for idx, case_obj in enumerate(demo_cases):
        fname = f"demo_case_{idx}.json"
        (out_path.parent / fname).write_text(
            json.dumps(case_obj, separators=(",", ":")), encoding="utf-8"
        )
        case_files.append(fname)
    (out_path.parent / "eval_summary.json").write_text(
        json.dumps(eval_summary, separators=(",", ":")), encoding="utf-8"
    )
    bundle = {
        "mode": "precomputed_replay",
        "banner": "Replay of precomputed results",
        "source_commit": _git_commit(),
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "selection_seed": 2026,
        "case_files": case_files,
        "eval_summary_file": "eval_summary.json",
    }
    out_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Exported {len(demo_cases)} real demo cases ({len(chosen_hits)} hits, {len(chosen_misses)} failures) "
        f"to {out_path} ({size_kb:.1f} KB)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
