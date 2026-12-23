#!/usr/bin/env python3
"""Run FaultLine benchmark evaluation across RCAEval suites and save results/."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import subprocess
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from faultline.evaluation import (
    CaseEvalRow,
    paired_cluster_bootstrap,
    score_ranking,
    summarize_rows,
)
from faultline.ingest import GroundTruthRecord, IncidentCase, load_case_with_truth, map_db_service
from faultline.onset import OnsetDistribution, estimate_onset
from faultline.rankers import (
    LearnedRanker,
    OnsetMarginalisedEnsemble,
    extract_service_features,
    get_ranker,
)

UNSUPERVISED_METHODS = [
    "random",
    "n_sigma",
    "baro_iqr",
    "alert_count",
    "graph_ppr",
    "ensemble_marginalised",
]
OFFSET_SHIFTS = (-120, -60, -30, 0, 30, 60, 120)


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 18), b""):
            h.update(chunk)
    return h.hexdigest()


def _clone_ablation(case: IncidentCase, use_logs: bool, use_traces: bool) -> IncidentCase:
    return IncidentCase(
        opaque_id=case.opaque_id,
        suite=case.suite,
        system=case.system,
        services=case.services,
        time_start_s=case.time_start_s,
        time_end_s=case.time_end_s,
        metrics=case.metrics,
        metric_map=case.metric_map,
        logs=case.logs if use_logs else None,
        traces=case.traces if use_traces else None,
        validation=case.validation,
        metadata=case.metadata,
    )


def evaluate_suite(
    data_dir: Path,
    cases_df: pd.DataFrame,
    suite: str,
    crop_seed: int = 42,
    run_ablations: bool = False,
    max_cases: int | None = None,
) -> tuple[list[CaseEvalRow], dict[str, Any]]:
    sub = cases_df[cases_df["suite"] == suite].reset_index(drop=True)
    if max_cases is not None:
        sub = sub.iloc[:max_cases]

    rows: list[CaseEvalRow] = []
    ablation_rows: dict[str, list[CaseEvalRow]] = {
        "metrics_only": [],
        "metrics_logs": [],
        "metrics_traces": [],
        "all_modalities": [],
        "ensemble_point_est": [],
        "ensemble_marginalised_est": [],
    }

    # Collect per-case features for LOSO learned rankers (memory-light: only Nx16 floats per case)
    loso_cache: list[dict[str, Any]] = []
    skipped_cases: list[dict[str, str]] = []
    loaded_count = 0

    for idx, row in enumerate(sub.itertuples(index=False), start=1):
        raw_name = str(row.case)
        if not (data_dir / raw_name / "metrics.parquet").exists():
            skipped_cases.append({"case": raw_name, "reason": "not_downloaded"})
            continue

        try:
            case, truth = load_case_with_truth(data_dir, row._asdict(), crop_seed=crop_seed)
        except Exception as exc:
            skipped_cases.append({"case": raw_name, "reason": str(exc)})
            continue

        if case.validation and not case.validation.valid:
            skipped_cases.append({"case": raw_name, "reason": "; ".join(case.validation.errors)})
            continue

        loaded_count += 1

        # 1. Estimate onset once per case
        t_onset0 = time.perf_counter()
        onset_dist: OnsetDistribution = estimate_onset(case)
        onset_ms = (time.perf_counter() - t_onset0) * 1000.0
        onset_err_s = onset_dist.map_onset_s - truth.inject_time_s

        # 2. Evaluate unsupervised methods under estimated onset and oracle + shifts
        for method in UNSUPERVISED_METHODS:
            ranker = get_ranker(method, seed=crop_seed)

            # Estimated onset
            t0 = time.perf_counter()
            onset_arg = onset_dist if method == "ensemble_marginalised" else onset_dist.map_onset_s
            res = ranker.rank(case, onset_arg)
            rt_ms = (time.perf_counter() - t0) * 1000.0 + onset_ms
            rank, ac1, ac3, ac5, avg5 = score_ranking(res.ranked_services, truth)
            rows.append(
                CaseEvalRow(
                    opaque_id=case.opaque_id,
                    suite=suite,
                    system=truth.system,
                    fault=truth.fault,
                    mapped_root_cause=truth.mapped_root_cause_service,
                    method=method,
                    onset_mode="estimated",
                    offset_s=0,
                    top1_service=res.ranked_services[0] if res.ranked_services else "",
                    top5_services=res.ranked_services[:5],
                    true_rank=rank,
                    ac1=ac1,
                    ac3=ac3,
                    ac5=ac5,
                    avg5=avg5,
                    onset_error_s=round(onset_err_s, 2),
                    runtime_ms=round(rt_ms, 2),
                )
            )

            # Oracle + shifted oracle sweep
            for shift in OFFSET_SHIFTS:
                eff_t = float(
                    np.clip(
                        truth.inject_time_s + shift,
                        case.time_start_s + 20.0,
                        case.time_end_s - 20.0,
                    )
                )
                t0 = time.perf_counter()
                res_o = ranker.rank(case, eff_t)
                rt_o = (time.perf_counter() - t0) * 1000.0
                r_o, a1, a3, a5, av5 = score_ranking(res_o.ranked_services, truth)
                rows.append(
                    CaseEvalRow(
                        opaque_id=case.opaque_id,
                        suite=suite,
                        system=truth.system,
                        fault=truth.fault,
                        mapped_root_cause=truth.mapped_root_cause_service,
                        method=method,
                        onset_mode="oracle" if shift == 0 else "oracle_shifted",
                        offset_s=shift,
                        top1_service=res_o.ranked_services[0] if res_o.ranked_services else "",
                        top5_services=res_o.ranked_services[:5],
                        true_rank=r_o,
                        ac1=a1,
                        ac3=a3,
                        ac5=a5,
                        avg5=av5,
                        onset_error_s=float(shift),
                        runtime_ms=round(rt_o, 2),
                    )
                )

        # 3. Extract features for LOSO learned rankers (both estimated & oracle onset)
        svcs_est, X_est = extract_service_features(case, onset_dist.map_onset_s)
        svcs_ora, X_ora = extract_service_features(case, truth.inject_time_s)
        loso_cache.append(
            {
                "truth": truth,
                "onset_err_s": onset_err_s,
                "onset_ms": onset_ms,
                "svcs_est": svcs_est,
                "X_est": X_est,
                "svcs_ora": svcs_ora,
                "X_ora": X_ora,
            }
        )

        # 4. Ablations on RE2 / RE3 if requested
        if run_ablations:
            ens = OnsetMarginalisedEnsemble()
            for cfg_name, ul, ut in [
                ("metrics_only", False, False),
                ("metrics_logs", True, False),
                ("metrics_traces", False, True),
                ("all_modalities", True, True),
            ]:
                sub_c = _clone_ablation(case, use_logs=ul, use_traces=ut)
                t0 = time.perf_counter()
                res_ab = ens.rank(sub_c, onset_dist)
                rt_ab = (time.perf_counter() - t0) * 1000.0 + onset_ms
                rk, a1, a3, a5, av5 = score_ranking(res_ab.ranked_services, truth)
                ablation_rows[cfg_name].append(
                    CaseEvalRow(
                        opaque_id=case.opaque_id,
                        suite=suite,
                        system=truth.system,
                        fault=truth.fault,
                        mapped_root_cause=truth.mapped_root_cause_service,
                        method=cfg_name,
                        onset_mode="estimated",
                        offset_s=0,
                        top1_service=res_ab.ranked_services[0] if res_ab.ranked_services else "",
                        top5_services=res_ab.ranked_services[:5],
                        true_rank=rk,
                        ac1=a1,
                        ac3=a3,
                        ac5=a5,
                        avg5=av5,
                        onset_error_s=round(onset_err_s, 2),
                        runtime_ms=round(rt_ab, 2),
                    )
                )

            # Point vs marginalised onset comparison
            for mode_name, o_arg in [
                ("ensemble_point_est", onset_dist.map_onset_s),
                ("ensemble_marginalised_est", onset_dist),
            ]:
                t0 = time.perf_counter()
                res_m = ens.rank(case, o_arg)
                rt_m = (time.perf_counter() - t0) * 1000.0 + onset_ms
                rk, a1, a3, a5, av5 = score_ranking(res_m.ranked_services, truth)
                ablation_rows[mode_name].append(
                    CaseEvalRow(
                        opaque_id=case.opaque_id,
                        suite=suite,
                        system=truth.system,
                        fault=truth.fault,
                        mapped_root_cause=truth.mapped_root_cause_service,
                        method=mode_name,
                        onset_mode="estimated",
                        offset_s=0,
                        top1_service=res_m.ranked_services[0] if res_m.ranked_services else "",
                        top5_services=res_m.ranked_services[:5],
                        true_rank=rk,
                        ac1=a1,
                        ac3=a3,
                        ac5=a5,
                        avg5=av5,
                        onset_error_s=round(onset_err_s, 2),
                        runtime_ms=round(rt_m, 2),
                    )
                )

        # Free memory for single-case-in-memory guarantee
        del case
        if idx % 25 == 0:
            gc.collect()
            print(f"  [{suite}] processed {loaded_count}/{len(sub)} cases...", flush=True)

    # 5. Leave-One-System-Out (LOSO) training & scoring for learned_logreg and learned_gbdt
    systems = sorted({c["truth"].system for c in loso_cache})
    if len(systems) >= 2:
        for onset_mode, x_key, s_key in [("estimated", "X_est", "svcs_est"), ("oracle", "X_ora", "svcs_ora")]:
            for model_type in ("logreg", "gbdt"):
                for holdout_sys in systems:
                    X_tr_list, y_tr_list = [], []
                    for item in loso_cache:
                        tr: GroundTruthRecord = item["truth"]
                        if tr.system == holdout_sys:
                            continue
                        svcs = item[s_key]
                        y_vec = np.array(
                            [1 if map_db_service(s) == tr.mapped_root_cause_service else 0 for s in svcs],
                            dtype=np.int32,
                        )
                        X_tr_list.append(item[x_key])
                        y_tr_list.append(y_vec)
                    if not X_tr_list:
                        continue
                    X_tr = np.vstack(X_tr_list)
                    y_tr = np.concatenate(y_tr_list)
                    model = LearnedRanker(model_type=model_type, seed=crop_seed).fit(X_tr, y_tr)

                    for item in loso_cache:
                        tr = item["truth"]
                        if tr.system != holdout_sys:
                            continue
                        svcs = item[s_key]
                        X_te = item[x_key]
                        t0 = time.perf_counter()
                        if model._fitted and model._model is not None and len(svcs) > 0:
                            probs = model._model.predict_proba(X_te)[:, 1]
                        else:
                            probs = X_te[:, 1] if len(X_te) else np.array([])
                        rt_ms = (time.perf_counter() - t0) * 1000.0 + (
                            item["onset_ms"] if onset_mode == "estimated" else 0.0
                        )
                        order = [
                            s
                            for s, _ in sorted(
                                zip(svcs, probs, strict=True), key=lambda x: (-float(x[1]), x[0])
                            )
                        ]
                        rk, a1, a3, a5, av5 = score_ranking(order, tr)
                        rows.append(
                            CaseEvalRow(
                                opaque_id=tr.opaque_id,
                                suite=suite,
                                system=tr.system,
                                fault=tr.fault,
                                mapped_root_cause=tr.mapped_root_cause_service,
                                method=f"learned_{model_type}",
                                onset_mode=onset_mode,
                                offset_s=0,
                                top1_service=order[0] if order else "",
                                top5_services=order[:5],
                                true_rank=rk,
                                ac1=a1,
                                ac3=a3,
                                ac5=a5,
                                avg5=av5,
                                onset_error_s=round(item["onset_err_s"], 2) if onset_mode == "estimated" else 0.0,
                                runtime_ms=round(rt_ms, 2),
                            )
                        )

    ablation_summary = (
        {k: summarize_rows(v) for k, v in ablation_rows.items() if v} if run_ablations else {}
    )
    meta = {
        "suite": suite,
        "_loso_cache": loso_cache,
        "loaded_cases": loaded_count,
        "skipped_cases": len(skipped_cases),
        "skipped_details": skipped_cases[:20],
        "ablations": ablation_summary,
    }
    return rows, meta


def build_suite_report(rows: list[CaseEvalRow], suite: str, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    suite_rows = [r for r in rows if r.suite == suite]
    methods = sorted({r.method for r in suite_rows})

    report: dict[str, Any] = {
        "suite": suite,
        "estimated_onset": {},
        "oracle_onset": {},
        "offset_curve": {},
        "per_system_estimated": {},
        "per_fault_estimated": {},
        "paired_vs_baro_iqr_estimated": {},
    }

    for m in methods:
        est_m = [r for r in suite_rows if r.method == m and r.onset_mode == "estimated"]
        ora_m = [r for r in suite_rows if r.method == m and r.onset_mode == "oracle" and r.offset_s == 0]
        if est_m:
            report["estimated_onset"][m] = summarize_rows(est_m, n_boot=n_boot, seed=seed)
        if ora_m:
            report["oracle_onset"][m] = summarize_rows(ora_m, n_boot=n_boot, seed=seed)

        # Offset curves for unsupervised methods
        curve: dict[str, Any] = {}
        for shift in OFFSET_SHIFTS:
            sh_rows = [
                r
                for r in suite_rows
                if r.method == m
                and r.offset_s == shift
                and r.onset_mode in ("oracle", "oracle_shifted")
            ]
            if sh_rows:
                curve[str(shift)] = summarize_rows(sh_rows, n_boot=n_boot, seed=seed)
        if curve:
            report["offset_curve"][m] = curve

        # Per system & per fault (estimated onset)
        if est_m:
            report["per_system_estimated"][m] = {
                sys_name: summarize_rows([r for r in est_m if r.system == sys_name], n_boot=n_boot, seed=seed)
                for sys_name in sorted({r.system for r in est_m})
            }
            report["per_fault_estimated"][m] = {
                flt: summarize_rows([r for r in est_m if r.fault == flt], n_boot=n_boot, seed=seed)
                for flt in sorted({r.fault for r in est_m})
            }

    # Paired bootstrap vs best simple baseline (baro_iqr) on estimated onset
    base_est = [r for r in suite_rows if r.method == "baro_iqr" and r.onset_mode == "estimated"]
    for m in methods:
        if m == "baro_iqr":
            continue
        est_m = [r for r in suite_rows if r.method == m and r.onset_mode == "estimated"]
        if est_m and base_est:
            report["paired_vs_baro_iqr_estimated"][m] = {
                "ac1": paired_cluster_bootstrap(est_m, base_est, "ac1", n_boot=n_boot, seed=seed),
                "avg5": paired_cluster_bootstrap(est_m, base_est, "avg5", n_boot=n_boot, seed=seed),
            }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FaultLine benchmark evaluation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/rcaeval"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--suite", choices=["RE1", "RE2", "RE3", "all"], default="all")
    parser.add_argument("--crop-seed", type=int, default=42)
    parser.add_argument("--boot-iters", type=int, default=1000)
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    t_start = time.monotonic()

    cases_df = pd.read_parquet(args.data_dir / "cases.parquet")
    suites = ["RE1", "RE2", "RE3"] if args.suite == "all" else [args.suite]

    all_rows: list[CaseEvalRow] = []
    suite_metas: dict[str, Any] = {}
    suite_reports: dict[str, Any] = {}

    for s in suites:
        print(f"Evaluating suite {s}...", flush=True)
        s_rows, s_meta = evaluate_suite(
            args.data_dir,
            cases_df,
            s,
            crop_seed=args.crop_seed,
            run_ablations=(s in ("RE2", "RE3")),
            max_cases=args.max_cases,
        )
        all_rows.extend(s_rows)
        s_meta.pop("_loso_cache", None)
        suite_metas[s] = s_meta
        suite_reports[s] = build_suite_report(s_rows, s, n_boot=args.boot_iters, seed=args.crop_seed)

    elapsed_s = time.monotonic() - t_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save per-case CSV (estimated and oracle offset=0 rows to keep committed CSV compact)
    csv_rows = [
        {
            **asdict(r),
            "top5_services": "|".join(r.top5_services),
        }
        for r in all_rows
        if r.onset_mode in ("estimated", "oracle") and r.offset_s == 0
    ]
    csv_path = args.out_dir / "eval_cases.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    summary_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "crop_seed": args.crop_seed,
        "boot_iters": args.boot_iters,
        "elapsed_s": round(elapsed_s, 2),
        "peak_rss_ram_mb": round(peak_rss_mb, 2),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(),
        },
        "suite_metadata": suite_metas,
        "suites": suite_reports,
    }
    summary_path = args.out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    manifest = {
        "generated_at_utc": summary_payload["generated_at_utc"],
        "git_commit": summary_payload["git_commit"],
        "files": {
            "eval_summary.json": _sha256_file(summary_path),
            "eval_cases.csv": _sha256_file(csv_path),
        },
        "case_counts": {s: suite_metas[s]["loaded_cases"] for s in suites},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Evaluation complete in {elapsed_s:.1f}s (peak OS RSS RAM: {peak_rss_mb:.1f} MB). "
        f"Saved to {args.out_dir}/."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
