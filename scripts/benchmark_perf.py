#!/usr/bin/env python3
"""Measure FaultLine hardware, per-case inference latency, peak RAM, and UI bundle size."""

from __future__ import annotations

import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
from tests.fixtures.synthetic import make_synthetic_case

from faultline.evidence import build_evidence
from faultline.onset import estimate_onset
from faultline.rankers import OnsetMarginalisedEnsemble
from faultline.trust import run_trust_lab


def main() -> int:
    n_runs = 15
    runtimes_ms: list[float] = []
    ens = OnsetMarginalisedEnsemble()

    for i in range(n_runs):
        case, _ = make_synthetic_case(opaque_id=f"fl_perf_{i:02d}", seed=100 + i)
        t0 = time.perf_counter()
        onset = estimate_onset(case)
        res = ens.rank(case, onset)
        _ = build_evidence(case, res, top_k=5)
        _ = run_trust_lab(case, onset.map_onset_s, method="ensemble_marginalised")
        runtimes_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    dist_dir = Path("web/dist/assets")
    bundle_kb = (
        round(sum(p.stat().st_size for p in dist_dir.glob("*") if p.is_file()) / 1024.0, 2)
        if dist_dir.exists()
        else None
    )

    out = {
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(),
        },
        "synthetic_e2e_runs": n_runs,
        "per_case_e2e_ms_median": round(float(np.median(runtimes_ms)), 2),
        "per_case_e2e_ms_p95": round(float(np.percentile(runtimes_ms, 95)), 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "ui_dist_assets_kb": bundle_kb,
    }
    Path("results/perf_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
